Label file format
==================

Each image file  <split>/images/<name>.<ext>
has exactly one matching label file  <split>/labels/<name>.txt

Label file content (2 lines):
  <class_id>
  # class_name: <class_name>

Example, for an image of class 'maca' (see data.yaml for its exact id):
  33
  # class_name: maca

This is a CLASSIFICATION label (what is the whole image), not an
object-detection annotation (where in the image, and how many objects).
There are no bounding-box coordinates anywhere in this package.
