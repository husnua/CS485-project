"""Prepare the sadness half of the two blinded forms described in decision D11."""
import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw

from .evaluate_sad import test_rows, write_csv


def prepare(out, dest):
    groups = test_rows(out)
    rng = random.Random(485)
    subjects = sorted(groups["reference"])
    cells = sorted({(age, gender) for age, gender, _ in subjects})
    by_cell = {cell: [s for s in subjects if s[:2] == cell] for cell in cells}
    for pool in by_cell.values():
        rng.shuffle(pool)
    forms = [[], []]
    for i, cell in enumerate(cells):
        for j, name in enumerate(["prompt_sad", "image_sad", "new_sad_A"]):
            for k, task in enumerate(["expression", "age"]):
                form = (i + j + k) % 2
                subject = by_cell[cell].pop()
                forms[form].append((task, groups[name][subject]))
    # Add neutral distractors; leave room for the angry half in the shared study.
    for i, cell in enumerate(rng.sample(cells, 4)):
        forms[i % 2].append(("expression", groups["reference"][by_cell[cell].pop()]))

    dest.mkdir(parents=True, exist_ok=False)
    key = []
    for items, version in zip(forms, ("A", "B")):
        rng.shuffle(items)
        folder = dest / version
        folder.mkdir()
        (folder / "intro.txt").write_text(
            "Yüz ifadeleri ve yaş algısı\n\n"
            "Bu çalışmada yapay zekâyla üretilmiş portreleri değerlendireceksiniz. "
            "Tek bir portre gördüğünüzde yüz ifadesini seçin. İki portre gördüğünüzde "
            "hangi kişinin daha yaşlı göründüğünü belirtin. Aynı yaşta göründüklerini "
            "de seçebilirsiniz. İlk izleniminiz yeterli. Katılım gönüllü ve anonimdir.\n",
            encoding="utf-8")
        n_pairs = sum(task == "age" for task, _ in items)
        order = ["A", "B"] if version == "A" else ["B", "A"]
        sides = (order * n_pairs)[:n_pairs]
        rng.shuffle(sides)
        questions = []
        for idx, (task, row) in enumerate(items, 1):
            qid = f"{version}{idx:02}"
            side = ""
            with Image.open(out / row["path"]) as im:
                image = im.convert("RGB")
            if task == "expression":
                question = "Bu yüzde hangi ifadeyi görüyorsunuz?"
                choices = "Nötr / Mutlu / Üzgün / Kızgın / Diğer"
            else:
                question = "Hangi portredeki kişi daha yaşlı görünüyor?"
                choices = "A / B / Aynı yaşta görünüyorlar"
                side = sides.pop()
                with Image.open(out / row["ref_path"]) as im:
                    neutral = im.convert("RGB")
                pair = [image, neutral] if side == "A" else [neutral, image]
                w, h = image.size
                image = Image.new("RGB", (w * 2, h + 32), "white")
                draw = ImageDraw.Draw(image)
                for j, portrait in enumerate(pair):
                    image.paste(portrait, (j * w, 32))
                    draw.text((j * w + w // 2, 8), "AB"[j], fill="black")
            image.save(folder / f"{qid}.png")
            questions.append(dict(id=qid, question=question, choices=choices))
            key.append(dict(id=qid, task=task, edited_side=side, name=row["name"],
                            scale=row["scale"], age=row["age"], gender=row["gender"],
                            seed=row["seed"], path=row["path"]))
        write_csv(folder / "questions.csv", questions)
    write_csv(dest / "private_key.csv", key)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dest", required=True, type=Path, help="new folder for both versions and organizer key")
    args = ap.parse_args()
    prepare(args.out, args.dest)
