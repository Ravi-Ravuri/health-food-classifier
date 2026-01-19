import random
from pathlib import Path
from PIL import Image

SRC_DIR = Path("data/images")
OUT_DIR = Path("data/processed")
IMG_SIZE = (224,224)
TRAIN_RATIO = 0.8
VALID_EXT = (".jpg",".jpeg",".png")
random.seed(42)

def prepare():
    (OUT_DIR/"train").mkdir(parents=True, exist_ok=True)
    (OUT_DIR/"test").mkdir(parents=True, exist_ok=True)

    for cls in SRC_DIR.iterdir():
        if not cls.is_dir(): continue
        images = [p for p in cls.iterdir() if p.suffix.lower() in VALID_EXT]
        random.shuffle(images)

        split = int(len(images)*TRAIN_RATIO)
        train_imgs = images[:split]
        test_imgs = images[split:]

        for name, imgs in [("train",train_imgs),("test",test_imgs)]:
            out = OUT_DIR/name/cls.name
            out.mkdir(parents=True, exist_ok=True)
            for i,img_path in enumerate(imgs):
                try:
                    img = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
                    img.save(out/f"{cls.name}_{i}.jpg")
                except:
                    pass

        print(f"{cls.name}: train={len(train_imgs)}, test={len(test_imgs)}")

    print("✅ Preprocessing completed")

if __name__=="__main__":
    prepare()
