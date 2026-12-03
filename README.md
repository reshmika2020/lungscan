# LungScan AI
1. Run `colab_train.ipynb` in Google Colab (Runtime > T4 GPU). It downloads the Kaggle data without a token, trains, and downloads `lung_model_files.zip`.
2. `pip install -r requirements.txt`, then `python app.py` and open http://127.0.0.1:5000
3. Log in as admin: `admin@lung.com` / `admin123` (change it). Admin page > Upload Colab files (unzip first).
   You can also train/test locally from the admin page using a folder with one sub-folder per class.
4. Users register, log in, upload X-rays, and see predictions, history, graphs and confusion matrix.


<img width="178" height="148" alt="lungs project image 1" src="https://github.com/user-attachments/assets/b5e645b8-8504-4073-9baf-dfcf41b76907" />
