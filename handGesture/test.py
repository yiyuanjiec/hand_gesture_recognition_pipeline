import zipfile

with zipfile.ZipFile("hand_landmarker.task", "r") as z:
    z.extractall("gesture2")