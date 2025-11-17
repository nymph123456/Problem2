import argparse
import json
import os
import glob

def extract_code(nb_path):
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    lines = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            src = cell.get("source", [])
            if isinstance(src, str):
                src_lines = src.splitlines(True)
            else:
                src_lines = src
            for line in src_lines:
                s = line.strip()
                if s.startswith("%") or s.startswith("!") or s.startswith("%%"):
                    continue
                lines.append(line)
            lines.append("\n")
    return ("".join(lines).strip() + "\n") if lines else ""

def write_output(nb_path, out_dir):
    base = os.path.splitext(os.path.basename(nb_path))[0]
    out_path = os.path.join(out_dir, base + ".py")
    code = extract_code(nb_path)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(code)
    return out_path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--glob", default="*.ipynb")
    args = parser.parse_args()
    paths = sorted(glob.glob(args.glob))
    if not os.path.isdir(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)
    outputs = []
    for p in paths:
        outputs.append(write_output(p, args.output_dir))
    print("\n".join(outputs))

if __name__ == "__main__":
    main()