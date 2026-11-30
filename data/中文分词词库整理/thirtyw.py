from pathlib import Path

base_dir = Path(__file__).resolve().parent
source_path = base_dir / "30wChinsesSeqDic.txt"
output_path = base_dir / "30wdict.txt"
count = 0

with source_path.open(encoding="gb18030") as source, output_path.open(
    "a", encoding="utf-8"
) as output:
    for line in source:
        temp_list = line.strip().split(" ")
        temp_sublist = temp_list[1].split("\t")
        if len(temp_sublist[1]) > 2:
            output.write(temp_sublist[1] + "\n")
            count += 1

print(f"Wrote {count} entries to {output_path.name}")
