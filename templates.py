import os
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='[%(asctime)s]: %(message)s')
                    

project_name= "price-pred" 



list_of_files= [
    ".github/workflows/.gitkeep",
    f"src/{project_name}/__init__.py",
    f"src/{project_name}/data/data.py",  
    f"src/{project_name}/models/models.py", 
    f"src/train.py", 
    f"src/evaulate.py",
    f"src/pipeline.py",
    "config/config.yaml",
    "params.yaml", 
    "main.py",
    "app.py",
    "DockerFile",
    "requirments.txt",
]


for filepath in list_of_files:
    filepath=Path(filepath)
    filedir, filename=os.path.split(filepath)


    if filedir != "":
        os.makedirs(filedir,exist_ok=True)
        logging.info(f"creating directory: {filedir} for the file: {filename}")

    if (not os.path.exists(filepath)) or (os.path.getsize(filepath)==0):
        with open(filepath, "w") as f:
            pass
            logging.info(f"creating n' empty file: {filepath}")