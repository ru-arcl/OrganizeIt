import base64
import io
import mimetypes
import urllib.error
import urllib.request
from typing import Any, Dict, List
from typing import Optional, Sequence, Union

import requests
from PIL import Image

from organize_it.config import CONFIG

OPENAI_API_KEY = CONFIG["openai_api_key"]
OPENAI_BASE_URL = CONFIG["openai_base_url"]
OPENAI_MODEL = CONFIG["openai_model"]
OPENAI_IMAGE_MODEL = CONFIG["openai_image_model"]

ImageInput = Union[str, Image.Image]


def _normalize_base_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if not url:
        raise ValueError("OPENAI_BASE_URL 不能为空。")
    if not url.startswith(("http://", "https://")):
        url = f"http://{url}"
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def _image_to_data_url(image: ImageInput) -> str:
    if isinstance(image, str):
        mime_type = mimetypes.guess_type(image)[0] or "image/png"
        with open(image, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"

    if isinstance(image, Image.Image):
        buffer = io.BytesIO()
        image_format = image.format or "PNG"
        image.save(buffer, format=image_format)
        mime_type = Image.MIME.get(image_format.upper(), "image/png")
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"

    raise TypeError("image 必须是 PIL.Image 或文件路径字符串")


def _image_to_file_part(image: ImageInput, index: int) -> tuple[str, str, bytes]:
    if isinstance(image, str):
        mime_type = mimetypes.guess_type(image)[0] or "image/png"
        with open(image, "rb") as f:
            return image.rsplit("/", 1)[-1] or f"image_{index}.png", mime_type, f.read()

    if isinstance(image, Image.Image):
        buffer = io.BytesIO()
        image_format = image.format or "PNG"
        image.save(buffer, format=image_format)
        mime_type = Image.MIME.get(image_format.upper(), "image/png")
        extension = mime_type.rsplit("/", 1)[-1]
        return f"image_{index}.{extension}", mime_type, buffer.getvalue()

    raise TypeError("image 必须是 PIL.Image 或文件路径字符串")


def _image_size(image: ImageInput) -> str:
    if isinstance(image, str):
        with Image.open(image) as im:
            width, height = im.size
        return f"{width}x{height}"

    if isinstance(image, Image.Image):
        width, height = image.size
        return f"{width}x{height}"

    raise TypeError("image 必须是 PIL.Image 或文件路径字符串")


def _ensure_images(
    images: Optional[Union[ImageInput, Sequence[ImageInput]]],
) -> Sequence[ImageInput]:
    if images is None:
        return []
    if isinstance(images, (str, Image.Image)):
        return [images]
    return list(images)


def _post_responses(
    payload: Dict[str, Any], *, api_key: str, base_url: str, timeout: float = 300
) -> Dict[str, Any]:
    url = f"{_normalize_base_url(base_url)}/responses"
    response = requests.post(
        url,
        json=payload,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def _extract_response_text(response: Dict[str, Any]) -> str:
    output_text = response.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    parts: List[str] = []
    for item in response.get("output", []) or []:
        for content in item.get("content", []) or []:
            text = content.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
    return "\n".join(parts).strip()


def _extract_response_image(response: Dict[str, Any]) -> Image.Image:
    data = response.get("data")
    if not isinstance(data, list) or not data:
        raise RuntimeError(f"未获取到有效图片结果: {response}")

    first = data[0]
    if not isinstance(first, dict):
        raise RuntimeError(f"图片结果格式错误: {response}")

    b64_json = first.get("b64_json")
    if isinstance(b64_json, str) and b64_json:
        image = Image.open(io.BytesIO(base64.b64decode(b64_json)))
        image.load()
        return image

    image_url = first.get("url")
    if isinstance(image_url, str) and image_url:
        with urllib.request.urlopen(image_url, timeout=120) as response_file:
            image = Image.open(io.BytesIO(response_file.read()))
            image.load()
            return image

    raise RuntimeError(f"图片结果缺少 b64_json 或 url: {response}")


def codex(
    prompt: str,
    images: Optional[Union[ImageInput, Sequence[ImageInput]]] = None,
    *,
    model: str = OPENAI_MODEL,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    temperature: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
    timeout: float = 300,
) -> str:
    key = api_key if api_key is not None else OPENAI_API_KEY
    url = base_url if base_url is not None else OPENAI_BASE_URL

    content = [{"type": "input_text", "text": prompt}]
    for image in _ensure_images(images):
        content.append({"type": "input_image", "image_url": _image_to_data_url(image)})

    payload = {
        "model": model,
        "input": [{"role": "user", "content": content}],
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if reasoning_effort is not None:
        payload["reasoning"] = {"effort": str(reasoning_effort)}

    response = _post_responses(payload, api_key=key, base_url=url, timeout=timeout)
    result = _extract_response_text(response)
    if not result:
        raise RuntimeError("未获取到有效文本结果。")
    return result


def codex_image(
    prompt: str,
    image: ImageInput,
    *,
    model: str = OPENAI_IMAGE_MODEL,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    quality: str = "high",
) -> Image.Image:
    key = api_key if api_key is not None else OPENAI_API_KEY
    url = base_url if base_url is not None else OPENAI_BASE_URL
    filename, mime_type, image_data = _image_to_file_part(image, 0)
    endpoint = f"{_normalize_base_url(url)}/images/edits"
    form = {
        "model": model,
        "prompt": prompt,
        "size": _image_size(image),
        "n": "1",
        "quality": quality,
        "output_format": "png",
    }

    response = requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {key}"},
        data=form,
        files=[("image", (filename, image_data, mime_type))],
        timeout=300,
    )
    response.raise_for_status()
    return _extract_response_image(response.json())
