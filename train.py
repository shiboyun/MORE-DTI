import os
from collections import defaultdict, Counter

import torch
import logging
import numpy as np
import torch.nn as nn
from tqdm import tqdm
import torch.nn.functional as F
from torch.utils.data import DataLoader
from argparse import ArgumentParser
from prefetch_generator import BackgroundGenerator
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, precision_recall_curve, auc
import pandas as pd

from utils.dataset import CustomDataSet
from utils.ema import EMA
from utils.tools import get_optimizer_and_scheduler, setup_seed
from utils.losses import WeightedContrastiveLoss
from models.entity_mean_owm import Model, collate_entity_batch


def getConfig():
    parser = ArgumentParser()

    parser.add_argument('--dataset', type=str, default="GPCR")

    """ train args """
    parser.add_argument('--device', type=str, default="cuda")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--Batch_size', type=int, default=32)
    parser.add_argument('--Epoch', type=int, default=100)
    parser.add_argument('--warmup_ratio', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--ema_decay', type=float, default=0.997)
    parser.add_argument('--early_stop_nums', type=int, default=15)

    parser.add_argument('--drug_encoder_learning_rate', type=float, default=2e-4)
    parser.add_argument('--protein_encoder_learning_rate', type=float, default=2e-4)
    parser.add_argument('--interaction_learning_rate', type=float, default=1e-4)

    """ Protein Model Parameters """
    parser.add_argument('--protein_max_length', type=int, default=2000)
    parser.add_argument('--protein_hidden_size', type=int, default=128)
    parser.add_argument('--protein_conv', type=int, default=40)
    parser.add_argument('--n_gram', type=int, default=3)

    """ Drug Model Parameters """
    parser.add_argument('--hidden_size', type=int, default=128)
    parser.add_argument('--bias', action='store_true', default=False)
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--activation', type=str, default='ELU',
                        choices=['ReLU', 'LeakyReLU', 'PReLU', 'tanh', 'SELU', 'ELU'])
    parser.add_argument('--undirected', action='store_true', default=True)

    """ Contrastive Learning Parameters """
    parser.add_argument('--use_contrastive_loss', action='store_true', default=True)
    parser.add_argument('--contrastive_weight', type=float, default=0.05)
    parser.add_argument('--contrastive_temperature', type=float, default=0.1)

    """ MoE Load Balancing Parameters """
    parser.add_argument('--moe_gate_weight', type=float, default=0)

    return parser.parse_args()


def evaluate(model, dataset_load, LOSS, args):
    model.eval()
    test_losses = []
    Y, P, S = [], [], []

    with torch.no_grad():
        for batch in dataset_load:
            inputs = {
                "mol_graph": batch["mol_graph"],
                "smiles": batch["smiles"].to(args.device),
                "smiles_mask": batch["smiles_mask"].to(args.device),
                "protein": batch["protein"].to(args.device),
                "protein_mask": batch["protein_mask"].to(args.device),
                "protein_graph": batch["protein_graph"].to(args.device),
                "drug_graph": batch["drug_graph"].to(args.device),
                "drug_entity_ids": batch["drug_entity_ids"].to(args.device),
                "protein_entity_ids": batch["protein_entity_ids"].to(args.device),
            }

            labels = batch["label"].to(args.device)
            predicted_scores = model(**inputs)

            loss = LOSS(predicted_scores, labels)
            correct_labels = labels.to('cpu').data.numpy()

            predicted_scores = F.softmax(predicted_scores, 1).to('cpu').data.numpy()
            predicted_labels = np.argmax(predicted_scores, axis=1)
            predicted_scores = predicted_scores[:, 1]

            Y.extend(correct_labels)
            P.extend(predicted_labels)
            S.extend(predicted_scores)
            test_losses.append(loss.item())

    try:
        if np.any(np.isnan(S)) or np.any(np.isinf(S)):
            S = np.nan_to_num(S, nan=0.0, posinf=1.0, neginf=0.0)

        unique_labels = np.unique(Y)
        if len(unique_labels) < 2:
            Precision = 1.0 if len(unique_labels) == 1 and unique_labels[0] == 1 else 0.0
            Recall = 1.0 if len(unique_labels) == 1 and unique_labels[0] == 1 else 0.0
            AUC = 0.5
            PRC = 0.5
            Accuracy = 1.0 if len(unique_labels) == 1 else 0.0
        else:
            Precision = precision_score(Y, P, zero_division=1)
            Recall = recall_score(Y, P)
            AUC = roc_auc_score(Y, S)
            tpr, fpr, _ = precision_recall_curve(Y, S)
            PRC = auc(fpr, tpr)
            Accuracy = accuracy_score(Y, P)

        test_loss = np.average(test_losses)
    except Exception as e:
        print(f"Metric computation error: {e}")
        Precision = 0.0
        Recall = 0.0
        AUC = 0.0
        PRC = 0.0
        Accuracy = 0.0
        test_loss = np.average(test_losses)

    return Y, P, test_loss, Accuracy, Precision, Recall, AUC, PRC


def shuffle_dataset(dataset, seed):
    np.random.seed(seed)
    np.random.shuffle(dataset)
    return dataset


def split_dataset(dataset, ratio):
    n = int(ratio * len(dataset))
    dataset_1, dataset_2 = dataset[:n], dataset[n:]
    return dataset_1, dataset_2


def split_sequence(sequence, ngram, word_dict):
    sequence = '-' + sequence + '='
    words = [word_dict[sequence[i:i + ngram]]
             for i in range(len(sequence) - ngram + 1)]
    return words


def expand_data(data_list, seq_to_structure):
    expanded_data = []
    for line in data_list:
        smiles, sequence, label = line
        if sequence in seq_to_structure:
            info = seq_to_structure[sequence]
            expanded_data.append([
                smiles, sequence, label,
                info['file_path'], info['source'],
                info['start_idx'], info['end_idx'], info['chain_id']
            ])
        else:
            expanded_data.append([smiles, sequence, label, "", "Unknown", 1, None, None])
    return expanded_data


if __name__ == "__main__":
    args = getConfig()
    setup_seed(args)

    os.makedirs(f'./log/{args.dataset}', exist_ok=True)
    logging.basicConfig(
        filename=f'./log/{args.dataset}/{args.dataset}_seed{args.seed}.log', level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s', filemode='w'
    )
    logging.info(args.__dict__)

    """ load data """
    with open(f"./data/{args.dataset}/raw/train.txt") as f:
        data_list = [x.strip().split(" ") for x in f.readlines()]
    with open(f"./data/{args.dataset}/raw/test.txt") as f:
        test_data_list = [x.strip().split(" ") for x in f.readlines()]

    data_list = shuffle_dataset(data_list, args.seed)
    train_data_list, valid_data_list = split_dataset(data_list, 0.8)

    sequence_mapping = pd.read_csv(f"./data/{args.dataset}/sequence_to_uniprot.csv")

    seq_to_structure = {}
    for _, row in sequence_mapping.iterrows():
        seq = row['sequence']
        seq_to_structure[seq] = {
            'file_path': row['file_path'],
            'source': row['chosen_source'],
            'start_idx': int(row['match_start']) if not pd.isna(row['match_start']) else 1,
            'end_idx': int(row['match_end']) if not pd.isna(row['match_end']) else None,
            'chain_id': row['chain_id'] if not pd.isna(row['chain_id']) else None,
        }

    train_data_list = expand_data(train_data_list, seq_to_structure)
    valid_data_list = expand_data(valid_data_list, seq_to_structure)
    test_data_list = expand_data(test_data_list, seq_to_structure)

    logging.info(f"Train: {len(train_data_list)}, Valid: {len(valid_data_list)}, Test: {len(test_data_list)}")
    train_sources = Counter([item[4] for item in train_data_list])
    logging.info(f"Train source distribution: {dict(train_sources)}")

    """ initialize n-gram word_dict """
    # Share one growing mapping across splits, as in 3D/main_human.py.
    word_dict = defaultdict(lambda: len(word_dict))
    encoded_splits = []
    for split_data in (train_data_list, valid_data_list, test_data_list):
        encoded_data = []
        for line in split_data:
            smiles, sequence, label, file_path, source, start_idx, end_idx, chain_id = line
            words = split_sequence(sequence, args.n_gram, word_dict)
            encoded_data.append([smiles, words, sequence, label, file_path, source, start_idx, end_idx, chain_id])
        encoded_splits.append(encoded_data)
    train_data_list, valid_data_list, test_data_list = encoded_splits

    logging.info(f"n_words: {len(word_dict)}")

    """ load train/test data """
    train_dataset = CustomDataSet(args, train_data_list)
    valid_dataset = CustomDataSet(args, valid_data_list)
    test_dataset = CustomDataSet(args, test_data_list)

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_dataset_load = DataLoader(
        train_dataset, batch_size=args.Batch_size, shuffle=True, num_workers=0,
        collate_fn=collate_entity_batch, generator=generator
    )
    valid_dataset_load = DataLoader(
        valid_dataset, batch_size=args.Batch_size, shuffle=False, num_workers=0,
        collate_fn=collate_entity_batch
    )
    test_dataset_load = DataLoader(
        test_dataset, batch_size=args.Batch_size, shuffle=False, num_workers=0,
        collate_fn=collate_entity_batch
    )

    """ create model """
    model = Model(args, len(word_dict))

    """ optimizer and scheduler """
    num_total_steps = len(train_dataset_load) * int(args.Epoch)
    optimizer, scheduler = get_optimizer_and_scheduler(args, model, num_total_steps)
    model = model.to(args.device)

    Loss = nn.CrossEntropyLoss(weight=None)

    contrastive_criterion = None
    if args.use_contrastive_loss:
        contrastive_criterion = WeightedContrastiveLoss(
            temperature=args.contrastive_temperature,
            learnable_temperature=False
        ).to(args.device)

    """ Start training """
    best_auc, best_aupr = 0.0, 0.0
    ema = EMA(model, decay=args.ema_decay)
    ema.register()

    step = 0
    early_stop = 0
    for epoch in range(1, args.Epoch + 1):
        torch.cuda.empty_cache()

        trian_pbar = tqdm(
            BackgroundGenerator(train_dataset_load),
            total=len(train_dataset_load), desc=f"[Epoch: {epoch}]")
        train_losses_in_epoch = []
        model.train()
        for batch in trian_pbar:
            step += 1

            optimizer.zero_grad()
            inputs = {
                "mol_graph": batch["mol_graph"],
                "smiles": batch["smiles"].to(args.device),
                "smiles_mask": batch["smiles_mask"].to(args.device),
                "protein": batch["protein"].to(args.device),
                "protein_mask": batch["protein_mask"].to(args.device),
                "protein_graph": batch["protein_graph"].to(args.device),
                "drug_graph": batch["drug_graph"].to(args.device),
                "drug_entity_ids": batch["drug_entity_ids"].to(args.device),
                "protein_entity_ids": batch["protein_entity_ids"].to(args.device),
            }

            trian_labels = batch["label"].to(args.device)

            if args.use_contrastive_loss:
                predicted_interaction, seq_embed_pooled, structure_embed_pooled, \
                    smile_embed_pooled, mol_embed_pooled, drug_3d_embed_pooled = \
                    model(**inputs, return_contrastive_embeddings=True)
            else:
                predicted_interaction = model(**inputs)

            task_loss = Loss(predicted_interaction, trian_labels)
            total_loss = task_loss
            protein_contrastive_loss = None
            drug_contrastive_loss = None

            if args.use_contrastive_loss:
                protein_contrastive_loss = contrastive_criterion(seq_embed_pooled, structure_embed_pooled)

                if drug_3d_embed_pooled is not None and mol_embed_pooled is not None:
                    drug_contrastive_loss = (
                        contrastive_criterion(mol_embed_pooled, drug_3d_embed_pooled) +
                        contrastive_criterion(smile_embed_pooled, drug_3d_embed_pooled) +
                        contrastive_criterion(smile_embed_pooled, mol_embed_pooled)
                    ) / 3
                    total_loss = task_loss + args.contrastive_weight * (protein_contrastive_loss + drug_contrastive_loss)
                else:
                    total_loss = task_loss + args.contrastive_weight * protein_contrastive_loss

            if hasattr(model, 'gate_loss'):
                total_loss = total_loss + args.moe_gate_weight * model.gate_loss

            train_losses_in_epoch.append(total_loss.item())

            if step % 100 == 0:
                log_info = f"[Step {step}] task_loss={task_loss.item():.4f}"
                if args.use_contrastive_loss and protein_contrastive_loss is not None:
                    log_info += f", protein_cl={protein_contrastive_loss.item():.6f}"
                    if drug_contrastive_loss is not None:
                        log_info += f", drug_cl={drug_contrastive_loss.item():.6f}"
                log_info += f", total_loss={total_loss.item():.4f}"
                logging.info(log_info)

            total_loss.backward()
            model.drug_moe.apply_owm_updates()
            model.protein_moe.apply_owm_updates()

            optimizer.step()
            scheduler.step()
            ema.update()

            trian_pbar.set_postfix(loss=np.average(train_losses_in_epoch))

        """ Validation & Test """
        ema.apply_shadow()

        _, _, _, _, valid_Precision, valid_Recall, valid_AUC, valid_PRC = evaluate(model, valid_dataset_load, Loss, args)
        _, _, _, _, test_Precision, test_Recall, test_AUC, test_PRC = evaluate(model, test_dataset_load, Loss, args)

        if best_auc < valid_AUC and best_aupr < valid_PRC:
            best_auc = valid_AUC
            best_aupr = valid_PRC
            torch.save(model.state_dict(), f"./checkpoints/{args.dataset}.bin")
            early_stop = 0
        else:
            early_stop += 1

        logging.info(
            f'Epoch: {epoch} '
            f'valid_AUC: {valid_AUC:.5f} valid_PRC: {valid_PRC:.5f} '
            f'valid_Precision: {valid_Precision:.5f} valid_Recall: {valid_Recall:.5f} '
            f'test_AUC: {test_AUC:.5f} test_PRC: {test_PRC:.5f} '
            f'test_Precision: {test_Precision:.5f} test_Recall: {test_Recall:.5f} '
            f'best_AUC: {best_auc:.5f} best_AUPR: {best_aupr:.5f}'
        )

        ema.restore()

        if early_stop >= args.early_stop_nums:
            break

    """ Final Test """
    model = Model(args, len(word_dict))
    model.load_state_dict(torch.load(f"./checkpoints/{args.dataset}.bin"))
    model.to(args.device)

    _, _, _, _, Precision, Recall, AUC, PRC = evaluate(model, test_dataset_load, Loss, args)

    logging.info(
        f'test_AUC: {AUC:.5f} test_PRC: {PRC:.5f} '
        f'test_Precision: {Precision:.5f} test_Recall: {Recall:.5f}'
    )
