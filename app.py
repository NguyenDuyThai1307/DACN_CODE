import os
import io
import csv
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, send_file, flash
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'malware_demo_secret_key'

# --- Model load (giữ nguyên) ---
MODEL_PATH = 'final_densenet_mixup_cutmix.h5'
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

class_names = {
    0: 'Adialer.C', 1: 'Agent.FYI', 2: 'Allaple.A', 3: 'Allaple.L', 4: 'Alueron.gen!J',
    5: 'Autorun.K', 6: 'C2LOP.P', 7: 'C2LOP.gen!g', 8: 'Dialplatform.B', 9: 'Dontovo.A',
    10: 'Fakerean', 11: 'Instantaccess', 12: 'Lolyda.AA1', 13: 'Lolyda.AA2', 14: 'Lolyda.AA3',
    15: 'Lolyda.AT', 16: 'Malex.gen!J', 17: 'Obfuscator.AD', 18: 'Rbot!gen', 19: 'Skintrim.N',
    20: 'Swizzor.gen!E', 21: 'Swizzor.gen!I', 22: 'VB.AT', 23: 'Wintrim.BX', 24: 'Yuner.A'
}

IMG_SIZE = (256, 256)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def predict_malware(img_path):
    img = Image.open(img_path).convert('RGB')
    img = img.resize(IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    preds = model.predict(img_array)
    idx = int(np.argmax(preds))
    return class_names.get(idx, f'Class_{idx}'), float(preds[0][idx])


@app.route('/', methods=['GET', 'POST'])
def index():
    # ensure history exists
    if 'history' not in session:
        session['history'] = []

    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            flash("Vui lòng chọn ảnh.", "err")
            return redirect(url_for('index'))

        # make filename unique to avoid collisions
        filename = datetime.now().strftime("%Y%m%d%H%M%S_") + secure_filename(file.filename)
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(file_path)

        label, confidence = predict_malware(file_path)

        # insert newest first
        session['history'].insert(0, {
            'image': filename,
            'label': label,
            'confidence': round(confidence * 100, 2),
            'time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
        session.modified = True

        # redirect to result page (GET) to avoid re-post on refresh
        return redirect(url_for('result', filename=filename, label=label, confidence=round(confidence * 100, 2)))

    return render_template('index.html')


@app.route('/result')
def result():
    filename = request.args.get('filename')
    label = request.args.get('label')
    confidence = request.args.get('confidence')
    if not filename:
        return redirect(url_for('index'))
    return render_template('result.html', image_path=filename, label=label, confidence=confidence)


@app.route('/history')
def history():
    hist = session.get('history', [])
    return render_template('history.html', history=hist)


@app.route('/delete/<int:index>', methods=['POST'])
def delete(index):
    # delete history item by index
    hist = session.get('history', [])
    if 0 <= index < len(hist):
        # optionally remove file from disk
        filename = hist[index].get('image')
        try:
            os.remove(os.path.join(UPLOAD_FOLDER, filename))
        except Exception:
            pass
        hist.pop(index)
        session['history'] = hist
        session.modified = True
        flash("Đã xóa bản ghi.", "ok")
    return redirect(url_for('history'))


@app.route('/edit/<int:index>', methods=['POST'])
def edit(index):
    hist = session.get('history', [])
    if 0 <= index < len(hist):
        new_label = request.form.get('new_label', '').strip()
        new_conf = request.form.get('new_confidence', '').strip()
        if new_label:
            hist[index]['label'] = new_label
        try:
            if new_conf:
                hist[index]['confidence'] = round(float(new_conf), 2)
        except Exception:
            pass
        session['history'] = hist
        session.modified = True
        flash("Cập nhật bản ghi.", "ok")
    return redirect(url_for('history'))


@app.route('/export')
def export_csv():
    hist = session.get('history', [])
    # create CSV in memory
    si = io.StringIO()
    writer = csv.writer(si)
    writer.writerow(['time', 'image', 'label', 'confidence'])
    for r in hist:
        writer.writerow([r.get('time'), r.get('image'), r.get('label'), r.get('confidence')])
    mem = io.BytesIO()
    mem.write(si.getvalue().encode('utf-8'))
    mem.seek(0)
    si.close()
    return send_file(mem,
                     mimetype='text/csv',
                     as_attachment=True,
                     download_name=f'malware_history_{datetime.now().strftime("%Y%m%d%H%M%S")}.csv')


# small util to sanitize filenames
from werkzeug.utils import secure_filename

if __name__ == '__main__':
    app.run(debug=True)
