import csv

base = "/home/sby/DTI/3D/data/bindingdb_cluster"

cols = [0, 1, 2]

def write_rows(src_path, dst_file, skip_header=True):
    with open(src_path, "r") as fin:
        reader = csv.reader(fin)
        if skip_header:
            next(reader)
        for row in reader:
            dst_file.write(" ".join(row[i] for i in cols) + "\n")

with open(f"{base}/test.txt", "w") as fout:
    write_rows(f"{base}/test.csv", fout)
    

with open(f"{base}/train.txt", "w") as fout:
    write_rows(f"{base}/train.csv", fout)
    write_rows(f"{base}/dev.csv", fout)

print("Done.")
