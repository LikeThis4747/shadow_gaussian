from pathlib import Path

from PIL import Image


def main() -> int:
    # in_path = Path("data/blender/bread1/envmap_1k.png")
    # out_path = Path("data/blender/bread1/envmap_1k_flip.png")

    in_path = Path("output/reflect/reflect-0128_1534/visualize/040000_env.png")
    out_path = Path("output/reflect/reflect-0128_1534/visualize/040000_env_flip.png")

    img = Image.open(in_path)
    img_flip = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img_flip.save(out_path)
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())