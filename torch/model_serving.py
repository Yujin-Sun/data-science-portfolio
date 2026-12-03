"""Local CPU inference API for the trained CIFAR-10 ResNet18 head model."""

from contextlib import asynccontextmanager
import base64
import binascii
import hashlib
import io
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
import torch
from torchvision.models import ResNet18_Weights

from models import CIFAR10_CLASSES, Cifar10Transfer

MAX_IMAGE_BYTES = 5 * 1024 * 1024
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "outputs" / "resnet_head.pt"


class Base64Image(BaseModel):
    image_base64: str = Field(max_length=7_000_000)


def prepare_image(data, transform):
    if not data:
        raise HTTPException(400, "비어 있는 파일입니다.")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "이미지는 5 MiB 이하여야 합니다.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"PNG", "JPEG", "WEBP"}:
                raise HTTPException(415, "PNG, JPEG, WEBP 이미지를 사용하세요.")
            if image.width * image.height > 20_000_000:
                raise HTTPException(413, "이미지 크기는 2천만 픽셀 이하여야 합니다.")
            image = ImageOps.exif_transpose(image).convert("RGB")
            return transform(image).unsqueeze(0)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "읽을 수 없는 이미지입니다.") from None


def predict_bytes(data, state):
    inputs = prepare_image(data, state.transform)
    with torch.inference_mode():
        probabilities = state.model(inputs).softmax(dim=1)[0]
    index = probabilities.argmax().item()
    return {
        "class_index": index, "class_name": state.classes[index],
        "score": probabilities[index].item(),
        "probabilities": dict(zip(state.classes, probabilities.tolist())),
    }


def create_app(model_path=None):
    path = Path(model_path) if model_path is not None else Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))

    @asynccontextmanager
    async def lifespan(app):
        torch.set_num_threads(2)
        if not path.is_file():
            raise FileNotFoundError("Trained checkpoint missing. Train a model and set MODEL_PATH to resnet_head.pt.")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("model_class") != "Cifar10Transfer" or checkpoint.get("model_name") != "resnet_head":
            raise ValueError("Expected a Cifar10Transfer resnet_head checkpoint")
        if checkpoint.get("class_names") != CIFAR10_CLASSES:
            raise ValueError("Checkpoint class names/order do not match CIFAR-10")
        if checkpoint.get("preprocessing") != "ResNet18_Weights.IMAGENET1K_V1.transforms()":
            raise ValueError("Unexpected checkpoint preprocessing")
        model = Cifar10Transfer(weights=None)  # Loading a checkpoint requires no network.
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        app.state.model = model.eval()
        app.state.classes = list(CIFAR10_CLASSES)
        app.state.transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
        app.state.model_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        yield

    app = FastAPI(title="CIFAR-10 Image Classification", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "model_class": "Cifar10Transfer", "device": "cpu", "model_sha256": request.app.state.model_sha256}

    @app.get("/classes")
    def classes(request: Request):
        return {"classes": request.app.state.classes}

    @app.post("/predict")
    def predict(request: Request, file: Annotated[UploadFile, File()]):
        return predict_bytes(file.file.read(MAX_IMAGE_BYTES + 1), request.app.state)

    @app.post("/predict/base64")
    def predict_base64(request: Request, body: Base64Image):
        try:
            data = base64.b64decode(body.image_base64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(400, "올바른 Base64 문자열이 아닙니다.") from None
        return predict_bytes(data, request.app.state)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=18518)
