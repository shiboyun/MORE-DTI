#!/usr/bin/env python3
"""
cif_to_pdb.py

将 AlphaFold / mmCIF (.cif 或 .cif.gz) 文件转换为 PDB 文件。
依赖：biopython

用法示例：
    python cif_to_pdb.py --input path/to/af_prediction.cif --output path/to/out.pdb
    python cif_to_pdb.py -i path/to/af_prediction.cif.gz -o out.pdb --model 0

如果输入是一个目录，会把目录下所有以 .cif 或 .cif.gz 结尾的文件全部转换（保留原名，扩展名改为 .pdb）。
"""
import argparse
import os
import sys
import gzip
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.PDBIO import PDBIO, Select
from Bio.PDB.Structure import Structure

class KeepAllSelect(Select):
    """PDBIO Select: 保留所有原子/残基/链（默认行为）"""
    def accept_model(self, model):
        return True
    def accept_chain(self, chain):
        return True
    def accept_residue(self, residue):
        return True
    def accept_atom(self, atom):
        return True

def convert_cif_to_pdb(in_path: str, out_path: str, model_index: int = 0, verbose: bool = True):
    """
    将单个 cif 文件转换为 pdb。
    in_path: 输入文件（.cif 或 .cif.gz）
    out_path: 输出文件路径（.pdb）
    model_index: 选择结构中的第 model_index 个 model（若只有一个则为 0）
    """
    if verbose:
        print(f"[convert] input: {in_path} -> output: {out_path} (model {model_index})")

    open_fn = gzip.open if in_path.endswith('.gz') else open
    if in_path.endswith('.gz'):
        fh = gzip.open(in_path, 'rt')
    else:
        fh = open(in_path, 'r')

    try:
        parser = MMCIFParser(QUIET=True)
        structure_id = os.path.splitext(os.path.basename(in_path))[0]
        structure = parser.get_structure(structure_id, fh)
    except Exception as e:
        print(f"[ERROR] failed to parse CIF: {in_path}\n  -> {e}", file=sys.stderr)
        fh.close()
        raise
    finally:
        try:
            fh.close()
        except Exception:
            pass

    models = list(structure.get_models())
    if len(models) == 0:
        raise RuntimeError(f"No models found in structure {in_path}")
    if model_index < 0 or model_index >= len(models):
        print(f"[WARNING] requested model index {model_index} out of range (0..{len(models)-1}), using 0")
        model_index = 0

    selected_model = models[model_index]

    from Bio.PDB import Structure as _Structure, Model as _Model
    new_structure = _Structure.Structure(structure_id + f"_m{model_index}")
    new_structure.add(selected_model)

    io = PDBIO()
    io.set_structure(new_structure)
    try:
        io.save(out_path, select=KeepAllSelect())
    except Exception as e:
        print(f"[ERROR] failed to write PDB to {out_path}: {e}", file=sys.stderr)
        raise

    if verbose:
        print(f"[OK] wrote {out_path}")

def batch_convert_directory(directory: str, out_dir: str = None, model_index: int = 0, verbose: bool = True):
    """如果输入是目录，则批量转换目录下的 .cif / .cif.gz"""
    if out_dir is None:
        out_dir = directory
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(os.listdir(directory))
    cif_files = [f for f in files if f.lower().endswith('.cif') or f.lower().endswith('.cif.gz')]
    if len(cif_files) == 0:
        print(f"[INFO] no .cif/.cif.gz files in {directory}")
        return
    for fname in cif_files:
        in_path = os.path.join(directory, fname)
        base = fname
        if base.endswith('.gz'):
            base = base[:-3]
        base = os.path.splitext(base)[0]
        out_path = os.path.join(out_dir, base + '.pdb')
        convert_cif_to_pdb(in_path, out_path, model_index=model_index, verbose=verbose)

def main():
    p = argparse.ArgumentParser(description="Convert mmCIF (.cif/.cif.gz) to PDB (Biopython-backed).")
    p.add_argument('--input', '-i', help="Input cif file or directory containing cif files", default="./data/CIF")
    p.add_argument('--output', '-o',  help="Output pdb file or directory (if input is dir)", default="./data/PDB")
    p.add_argument('--model', type=int, default=0, help="Model index to extract (default 0)")
    p.add_argument('--no-verbose', dest='verbose', action='store_false', help="Disable verbose logging")
    args = p.parse_args()

    in_path = args.input
    out_path = args.output
    model_idx = args.model
    verbose = args.verbose

    if os.path.isdir(in_path):
        out_dir = out_path if out_path is not None else in_path
        batch_convert_directory(in_path, out_dir=out_dir, model_index=model_idx, verbose=verbose)
    else:
        if out_path is None:
            base = os.path.basename(in_path)
            if base.endswith('.gz'):
                base = base[:-3]
            out_name = os.path.splitext(base)[0] + '.pdb'
            out_path = os.path.join(os.path.dirname(in_path) or '.', out_name)
        convert_cif_to_pdb(in_path, out_path, model_index=model_idx, verbose=verbose)

if __name__ == '__main__':
    main()
