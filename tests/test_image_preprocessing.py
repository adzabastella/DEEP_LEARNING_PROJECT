from PIL import Image

from image_classification.preprocessing import Letterbox, get_transforms


def test_letterbox_keeps_fixed_size():
    image = Image.new("RGB", (300, 100))
    assert Letterbox((224, 224))(image).size == (224, 224)


def test_transform_tensor_shape():
    tensor = get_transforms("test")(Image.new("RGB", (120, 90)))
    assert tuple(tensor.shape) == (3, 224, 224)
