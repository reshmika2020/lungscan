import os, json, numpy as np
from PIL import Image
M = 'models'; MODEL = f'{M}/lung_model.keras'; CLS = f'{M}/class_names.json'; MET = f'{M}/metrics.json'
_c = {}; STATE = {'busy': False, 'msg': 'idle'}

def classes():
    return json.load(open(CLS)) if os.path.exists(CLS) else []
def metrics():
    return json.load(open(MET)) if os.path.exists(MET) else {}
def load():
    if 'm' not in _c:
        import tensorflow as tf
        _c['m'] = tf.keras.models.load_model(MODEL)
    return _c['m'], classes()
def predict(path):
    m, c = load()
    x = np.asarray(Image.open(path).convert('RGB').resize((224, 224)), dtype='float32')[None]
    p = m.predict(x, verbose=0)[0]
    return c[int(p.argmax())], float(p.max()), {c[i]: float(v) for i, v in enumerate(p)}

def _eval(model, ds, c):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score
    y, p = [], []
    for x, l in ds:
        p += list(model.predict_on_batch(x).argmax(1)); y += list(l.numpy())
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average='macro', zero_division=0)
    return dict(accuracy=float(accuracy_score(y, p)), precision=float(pr), recall=float(rc), f1=float(f1),
                confusion=confusion_matrix(y, p, labels=range(len(c))).tolist(), classes=c)
def _save(d):
    m = metrics(); m.update(d); json.dump(m, open(MET, 'w'))

def train(folder, epochs=5):
    import tensorflow as tf
    from tensorflow.keras import layers, models
    kw = dict(validation_split=.2, seed=1, image_size=(224, 224), batch_size=32)
    tr = tf.keras.utils.image_dataset_from_directory(folder, subset='training', **kw)
    va = tf.keras.utils.image_dataset_from_directory(folder, subset='validation', **kw)
    c = tr.class_names
    base = tf.keras.applications.MobileNetV2(include_top=False, weights='imagenet', input_shape=(224, 224, 3), pooling='avg')
    base.trainable = False
    i = layers.Input((224, 224, 3)); x = layers.Rescaling(1/127.5, offset=-1)(i)
    x = layers.Dropout(.3)(base(x, training=False)); o = layers.Dense(len(c), activation='softmax')(x)
    model = models.Model(i, o)
    model.compile('adam', 'sparse_categorical_crossentropy', metrics=['accuracy'])
    h = model.fit(tr, validation_data=va, epochs=epochs)
    model.save(MODEL); json.dump(c, open(CLS, 'w')); _c.clear()
    _save(dict(_eval(model, va, c), history={k: [float(v) for v in vs] for k, vs in h.history.items()}))

def test(folder, _=0):
    import tensorflow as tf
    m, c = load()
    ds = tf.keras.utils.image_dataset_from_directory(folder, image_size=(224, 224), batch_size=32, class_names=c)
    _save(_eval(m, ds, c))

def run(kind, folder, epochs=5):
    STATE.update(busy=True, msg=kind + 'ing...')
    try:
        (train if kind == 'train' else test)(folder, epochs); STATE['msg'] = kind + ' finished'
    except Exception as e:
        STATE['msg'] = 'Error: ' + str(e)
    STATE['busy'] = False
