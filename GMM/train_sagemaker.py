import os
import sys
import tarfile

CODE_DIR = '/opt/ml/code'
TRAINING_DIR = '/opt/ml/input/data/training'
DATA_DIR = os.path.join(TRAINING_DIR, 'data')

code_tar = os.path.join(CODE_DIR, 'gmm_code.tar.gz')
if os.path.exists(code_tar):
    with tarfile.open(code_tar, 'r:gz') as tar:
        tar.extractall(CODE_DIR)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

data_tar = os.path.join(TRAINING_DIR, 'data.tar.gz')
if os.path.exists(data_tar) and not os.path.isdir(DATA_DIR):
    with tarfile.open(data_tar, 'r:gz') as tar:
        tar.extractall(TRAINING_DIR)

import train

if __name__ == '__main__':
    train.main()
