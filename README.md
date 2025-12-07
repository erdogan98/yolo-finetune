# YOLO- object detection finetuning

**please run**

```bash
python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt
```

For fine-tuning, you should experiment on models that are equal to ‘m’ size or smaller as you need
Of course if you have enough GPU memory. feel free to use bigger models.

Before finetuning, you should roboflow.com or similar service and annotate all of your data then export annotated data into
YOLO format with images this should generate a folder with everything you need place it next to your .yaml file then adjust the addresses in the .yaml file.



