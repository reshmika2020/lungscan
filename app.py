import os, sqlite3, threading, uuid
from functools import wraps
from flask import Flask, render_template, request, redirect, url_for, session, flash, send_from_directory, jsonify
from werkzeug.security import generate_password_hash as gh, check_password_hash as ch
from werkzeug.utils import secure_filename
import ml

app = Flask(__name__); app.secret_key = 'change-this-secret'
os.makedirs('uploads', exist_ok=True); os.makedirs('models', exist_ok=True)

def db():
    c = sqlite3.connect('app.db'); c.row_factory = sqlite3.Row; return c
with db() as c:
    c.executescript("create table if not exists users(id integer primary key,name,email unique,pw,role default 'user');"
                    "create table if not exists preds(id integer primary key,uid,file,label,conf,actual,ts default current_timestamp);")
    if not c.execute("select 1 from users where role='admin'").fetchone():
        c.execute('insert into users(name,email,pw,role) values(?,?,?,?)', ('Admin', 'admin@lung.com', gh('admin123'), 'admin'))

def need(role=None):
    def deco(f):
        @wraps(f)
        def w(*a, **k):
            if 'uid' not in session: return redirect(url_for('login'))
            if role and session['role'] != role: return redirect(url_for('dashboard'))
            return f(*a, **k)
        return w
    return deco

@app.route('/')
def home(): return redirect(url_for('dashboard'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        try:
            with db() as c: c.execute('insert into users(name,email,pw) values(?,?,?)', (request.form['name'], request.form['email'].lower(), gh(request.form['password'])))
            flash('Account created. Please log in.'); return redirect(url_for('login'))
        except sqlite3.IntegrityError: flash('That email is already registered.')
    return render_template('auth.html', mode='register')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        u = db().execute('select * from users where email=?', (request.form['email'].lower(),)).fetchone()
        if u and ch(u['pw'], request.form['password']):
            session.update(uid=u['id'], name=u['name'], role=u['role'])
            return redirect(url_for('admin' if u['role'] == 'admin' else 'dashboard'))
        flash('Wrong email or password.')
    return render_template('auth.html', mode='login')

@app.route('/logout')
def logout(): session.clear(); return redirect(url_for('login'))

@app.route('/files/<f>')
@need()
def files(f): return send_from_directory('uploads', f)

@app.route('/dashboard', methods=['GET', 'POST'])
@need()
def dashboard():
    res = None; classes = ml.classes()
    if request.method == 'POST':
        f = request.files.get('image')
        if not f or not f.filename: flash('Choose an X-ray image first.')
        elif not os.path.exists(ml.MODEL): flash('No trained model yet. Ask the admin to train or upload one.')
        else:
            name = uuid.uuid4().hex[:8] + '_' + secure_filename(f.filename); f.save(os.path.join('uploads', name))
            label, conf, probs = ml.predict(os.path.join('uploads', name))
            with db() as c: c.execute('insert into preds(uid,file,label,conf,actual) values(?,?,?,?,?)', (session['uid'], name, label, conf, request.form.get('actual') or None))
            res = dict(file=name, label=label, conf=conf, probs=probs)
    rows = db().execute('select * from preds where uid=? order by id desc', (session['uid'],)).fetchall()
    idx = {k: i for i, k in enumerate(classes)}; ucm = [[0] * len(classes) for _ in classes]
    for r in rows:
        if r['actual'] in idx and r['label'] in idx: ucm[idx[r['actual']]][idx[r['label']]] += 1
    dist = {}
    for r in rows: dist[r['label']] = dist.get(r['label'], 0) + 1
    return render_template('dashboard.html', res=res, rows=rows, classes=classes, m=ml.metrics(), ucm=ucm, dist=dist)

@app.route('/admin')
@need('admin')
def admin():
    with db() as c:
        users = c.execute('select count(*) from users').fetchone()[0]
        dist = {r['label']: r['n'] for r in c.execute('select label,count(*) n from preds group by label')}
        recent = c.execute('select p.*,u.name from preds p join users u on u.id=p.uid order by p.id desc limit 10').fetchall()
    return render_template('admin.html', m=ml.metrics(), users=users, dist=dist, recent=recent, st=ml.STATE)

@app.route('/admin/status')
@need('admin')
def status(): return jsonify(ml.STATE)

@app.post('/admin/<kind>')
@need('admin')
def admin_action(kind):
    if kind == 'upload':
        for field, path in (('model', ml.MODEL), ('classes', ml.CLS), ('metrics', ml.MET)):
            f = request.files.get(field)
            if f and f.filename: f.save(path)
        ml._c.clear(); flash('Model files uploaded.')
    elif kind in ('train', 'test') and not ml.STATE['busy']:
        threading.Thread(target=ml.run, args=(kind, request.form['folder'], int(request.form.get('epochs', 5))), daemon=True).start()
        flash(kind.capitalize() + ' started. Watch the status below.')
    else: flash('Busy or invalid request.')
    return redirect(url_for('admin'))

if __name__ == '__main__': app.run(debug=True)
