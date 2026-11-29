# SGMamba
SGMamba: A Semantic-Guided Global-Local Mamba Network for Multi-Organ Segmentation 

![演示截图](./image/SGMamba.png)

### Install mamba

```bash
cd mamba

python setup.py install
```

### Install monai 

```bash
pip install monai
```



## Preprocessing, training, testing, inference, and metrics computation

### Data downloading 
BraTS2023:
Download from OneDrive [https://hkustgz-my.sharepoint.com/:f:/g/personal/zxing565_connect_hkust-gz_edu_cn/EqqaINbHRxREuIj0XGicY2EBv8hjwEFKgFOhF_Ub0mvENw?e=yTpE9B](https://hkustgz-my.sharepoint.com/:f:/g/personal/zxing565_connect_hkust-gz_edu_cn/EqqaINbHRxREuIj0XGicY2EBv8hjwEFKgFOhF_Ub0mvENw?e=yTpE9B)

KiTS2023:
Download from https://github.com/neheller/kits23

AMOS2022:
Download from https://zenodo.org/records/7155725#.Y0OOCOxBztM

### Preprocessing

we need to run the pre-processing code to do resample, normalization, and crop processes.

```bash 
python preprocess_xxx.py
```

### Training 

When the pre-processing process is done, we can train our model.

We mainly use the pre-processde data from last step: **data_dir = "./data/fullres/train"**


```bash 
python train.py
```






## Acknowledgement
Many thanks for these repos for their great contribution!

[https://github.com/ge-xing/SegMamba](https://github.com/ge-xing/SegMamba)

[https://github.com/MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet)

[https://github.com/Project-MONAI/MONAI](https://github.com/Project-MONAI/MONAI)





