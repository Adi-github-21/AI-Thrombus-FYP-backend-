import argparse
import json
import os
import uuid
import numpy as np
from PIL import Image

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf  # noqa: E402


def get_model_loader():
    keras_api = getattr(tf, "keras", None)
    if keras_api is not None and hasattr(keras_api, "models"):
        return keras_api.models.load_model
    raise RuntimeError(
        "TensorFlow is installed incorrectly (tensorflow.keras is missing). "
        "Reinstall TensorFlow in your active Python environment."
    )


def ensure_rgb(image):
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def get_hwc_from_input_shape(model):
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]

    if len(shape) != 4:
        raise ValueError(f"Unsupported input shape: {shape}")

    h = shape[1] if shape[1] is not None else 224
    w = shape[2] if shape[2] is not None else 224
    c = shape[3] if shape[3] is not None else 3
    return int(h), int(w), int(c)


def preprocess_image(img_path, target_hwc):
    image = Image.open(img_path)
    h, w, c = target_hwc
    if c == 1:
        image = image.convert("L")
    else:
        image = ensure_rgb(image)
    resized = image.resize((w, h))
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    if c == 1 and arr.ndim == 2:
        arr = np.expand_dims(arr, axis=-1)
    batch = np.expand_dims(arr, axis=0)
    return image, batch


def squeeze_prediction(pred):
    out = np.array(pred)
    out = np.squeeze(out)
    if out.ndim == 2:
        return out
    if out.ndim == 3:
        return out
    raise ValueError(f"Unsupported segmentation output shape after squeeze: {out.shape}")


def to_mask(pred_2d, original_size):
    if pred_2d.ndim == 3:
        if pred_2d.shape[-1] > 1:
            pred_2d = np.argmax(pred_2d, axis=-1).astype(np.float32)
        else:
            pred_2d = pred_2d[..., 0]
    pred_2d = np.clip(pred_2d, 0.0, 1.0)
    mask = (pred_2d > 0.5).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask, mode="L").resize(original_size)
    return mask_img


def save_overlay(original_rgb, mask_img, path):
    original = np.array(original_rgb, dtype=np.uint8)
    mask = np.array(mask_img, dtype=np.uint8)

    red_overlay = np.zeros_like(original)
    red_overlay[..., 0] = 255
    alpha = (mask > 127).astype(np.float32)[..., np.newaxis] * 0.4
    blended = (original * (1 - alpha) + red_overlay * alpha).astype(np.uint8)
    Image.fromarray(blended).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--detection_model", required=True)
    parser.add_argument("--segmentation_model", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    load_model = get_model_loader()
    detection_model = load_model(args.detection_model, compile=False)
    segmentation_model = load_model(args.segmentation_model, compile=False)

    det_hwc = get_hwc_from_input_shape(detection_model)
    seg_hwc = get_hwc_from_input_shape(segmentation_model)

    original_rgb, det_input = preprocess_image(args.image, det_hwc)
    if original_rgb.mode != "RGB":
        original_rgb = original_rgb.convert("RGB")
    _, seg_input = preprocess_image(args.image, seg_hwc)

    detection_pred = detection_model.predict(det_input, verbose=0)
    thrombus_probability = float(np.ravel(detection_pred)[0])
    has_thrombus = thrombus_probability >= 0.5

    seg_pred = segmentation_model.predict(seg_input, verbose=0)
    seg_pred = squeeze_prediction(seg_pred)
    mask_img = to_mask(seg_pred, original_rgb.size)

    uid = uuid.uuid4().hex
    mask_file = f"{uid}_mask.png"
    overlay_file = f"{uid}_overlay.png"
    mask_path = os.path.join(args.output_dir, mask_file)
    overlay_path = os.path.join(args.output_dir, overlay_file)

    mask_img.save(mask_path)
    save_overlay(original_rgb, mask_img, overlay_path)

    result = {
      "thrombus_probability": thrombus_probability,
      "has_thrombus": has_thrombus,
      "mask_url": f"/results/{mask_file}",
      "overlay_url": f"/results/{overlay_file}"
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
