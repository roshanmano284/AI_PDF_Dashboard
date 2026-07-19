import zipfile

with zipfile.ZipFile("datasets/archive (8).zip") as z:
    folders = sorted(set(name.split("/")[0] for name in z.namelist()))
    print(folders)       