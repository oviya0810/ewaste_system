"""
Electronic Waste Classification and Recycling Recommendation System
Main Flask Application
"""

import os
import json
import math
import uuid
from datetime import datetime
from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, jsonify, session
)
from flask_sqlalchemy import SQLAlchemy
from flask_login import (
    LoginManager, UserMixin, login_user, logout_user,
    login_required, current_user
)
from flask_bcrypt import Bcrypt
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np

# ── App Configuration ──────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'ewaste-secret-key-2024-change-in-production')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///ewaste.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message_category = 'info'

# ── Database Models ────────────────────────────────────────────────────────────

class User(db.Model, UserMixin):
    """Stores registered users."""
    __tablename__ = 'users'
    id           = db.Column(db.Integer, primary_key=True)
    username     = db.Column(db.String(80),  unique=True, nullable=False)
    email        = db.Column(db.String(120), unique=True, nullable=False)
    password     = db.Column(db.String(255), nullable=False)
    created_at   = db.Column(db.DateTime, default=datetime.utcnow)
    uploads      = db.relationship('Upload', backref='user', lazy=True)

    def __repr__(self):
        return f'<User {self.username}>'


class Upload(db.Model):
    """Stores every uploaded image and its classification result."""
    __tablename__ = 'uploads'
    id             = db.Column(db.Integer, primary_key=True)
    user_id        = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    filename       = db.Column(db.String(255), nullable=False)
    original_name  = db.Column(db.String(255), nullable=False)
    category       = db.Column(db.String(100))
    confidence     = db.Column(db.Float)
    hazard_level   = db.Column(db.String(50))
    uploaded_at    = db.Column(db.DateTime, default=datetime.utcnow)
    recommendation = db.Column(db.Text)   # JSON string


class RecyclingCenter(db.Model):
    """Sample recycling-center database."""
    __tablename__ = 'recycling_centers'
    id           = db.Column(db.Integer, primary_key=True)
    name         = db.Column(db.String(200), nullable=False)
    address      = db.Column(db.String(300), nullable=False)
    city         = db.Column(db.String(100), nullable=False)
    state        = db.Column(db.String(100))
    phone        = db.Column(db.String(20))
    email        = db.Column(db.String(120))
    latitude     = db.Column(db.Float)
    longitude    = db.Column(db.Float)
    accepts      = db.Column(db.String(500))  # comma-separated categories
    website      = db.Column(db.String(200))


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# ── Recycling Knowledge Base ───────────────────────────────────────────────────

RECYCLING_DATA = {
    "Battery": {
        "hazard_level": "High",
        "hazard_color": "danger",
        "materials": ["Lithium", "Cobalt", "Manganese", "Lead", "Cadmium"],
        "recycling_method": "Send to a certified battery recycling center. Never incinerate or crush.",
        "environmental_impact": "Batteries contain heavy metals that leach into soil and groundwater, causing long-term ecological damage.",
        "safety_precautions": [
            "Do not puncture or crush the battery.",
            "Store in a cool, dry place away from flammable materials.",
            "Use insulating tape on terminals before disposal.",
            "Never mix with household waste."
        ],
        "recyclable_materials": ["Lithium", "Cobalt", "Nickel", "Lead", "Plastic casing"],
        "icon": "🔋"
    },
    "PCB": {
        "hazard_level": "Medium",
        "hazard_color": "warning",
        "materials": ["Copper", "Gold", "Silver", "Lead solder", "Fiberglass"],
        "recycling_method": "Send to an e-waste dismantling facility with proper smelting capabilities.",
        "environmental_impact": "PCBs contain lead solder and flame retardants. Improper disposal releases toxic fumes.",
        "safety_precautions": [
            "Wear gloves when handling — lead solder is toxic.",
            "Do not burn; toxic gases are released.",
            "Keep away from children.",
            "Label as hazardous waste."
        ],
        "recyclable_materials": ["Copper", "Gold", "Silver", "Palladium", "Tin"],
        "icon": "🖥️"
    },
    "Mobile Phone": {
        "hazard_level": "Medium",
        "hazard_color": "warning",
        "materials": ["Lithium battery", "Copper", "Gold", "Rare earth elements", "Plastic"],
        "recycling_method": "Return to manufacturer take-back program or certified e-waste collector.",
        "environmental_impact": "Contains rare earth metals and lithium batteries. Mining these materials causes significant environmental disruption.",
        "safety_precautions": [
            "Remove the battery before disposal if possible.",
            "Wipe all personal data before recycling.",
            "Do not dispose in regular trash.",
            "Check manufacturer recycling programs."
        ],
        "recyclable_materials": ["Gold", "Silver", "Copper", "Lithium", "Aluminum", "Glass"],
        "icon": "📱"
    },
    "Laptop": {
        "hazard_level": "Medium",
        "hazard_color": "warning",
        "materials": ["Lithium battery", "Aluminum", "Copper", "LCD screen", "Plastics"],
        "recycling_method": "Use manufacturer take-back or certified e-waste recycler. Separate battery for special disposal.",
        "environmental_impact": "Laptops contain multiple hazardous components including mercury in older screens and lithium batteries.",
        "safety_precautions": [
            "Remove and recycle battery separately.",
            "Wipe hard drive completely (use data destruction software).",
            "LCD screens may contain mercury — handle carefully.",
            "Never discard in regular waste."
        ],
        "recyclable_materials": ["Aluminum", "Copper", "Gold", "Silver", "Steel", "Plastic"],
        "icon": "💻"
    },
    "Charger": {
        "hazard_level": "Low",
        "hazard_color": "success",
        "materials": ["Copper wiring", "Plastic casing", "Electronic components"],
        "recycling_method": "Drop off at e-waste collection point or retailer take-back program.",
        "environmental_impact": "Plastic and copper contribute to waste; relatively low hazard but should not go to landfill.",
        "safety_precautions": [
            "Do not dispose in general waste.",
            "Bundle cables neatly to avoid tangling at recycling.",
            "Check for retailer collection points."
        ],
        "recyclable_materials": ["Copper", "Plastic", "Ferrous metals"],
        "icon": "🔌"
    },
    "Cable": {
        "hazard_level": "Low",
        "hazard_color": "success",
        "materials": ["Copper", "PVC insulation", "Ferrous connectors"],
        "recycling_method": "Drop at cable/metal recycler or e-waste collection. Copper is highly recyclable.",
        "environmental_impact": "PVC insulation can release dioxins if burned. Copper is valuable and should be recovered.",
        "safety_precautions": [
            "Do not burn cables to recover copper — extremely toxic.",
            "Separate by metal type if possible.",
            "Deliver to licensed scrap dealer."
        ],
        "recyclable_materials": ["Copper", "Aluminum", "Steel connectors"],
        "icon": "🔗"
    },
    "Keyboard": {
        "hazard_level": "Low",
        "hazard_color": "success",
        "materials": ["Plastic", "Copper traces", "Steel plate", "Rubber domes"],
        "recycling_method": "E-waste collection center or municipal electronics drop-off.",
        "environmental_impact": "Largely plastic; relatively low hazard. Plastics take hundreds of years to decompose.",
        "safety_precautions": [
            "Remove any batteries (wireless keyboards).",
            "Do not mix with household recycling.",
            "Clean before donation if functional."
        ],
        "recyclable_materials": ["Plastic", "Steel", "Copper", "Aluminum"],
        "icon": "⌨️"
    },
    "Mouse": {
        "hazard_level": "Low",
        "hazard_color": "success",
        "materials": ["Plastic", "Copper wiring", "Optical sensor", "Scroll wheel"],
        "recycling_method": "E-waste drop-off center or manufacturer take-back.",
        "environmental_impact": "Primarily plastic with minor electronic components. Low immediate hazard.",
        "safety_precautions": [
            "Remove batteries from wireless models.",
            "Do not discard in regular bin.",
            "Donate if still functional."
        ],
        "recyclable_materials": ["Plastic", "Copper", "Steel"],
        "icon": "🖱️"
    },
    "Monitor": {
        "hazard_level": "High",
        "hazard_color": "danger",
        "materials": ["LCD panel", "Mercury (older CRT)", "Lead glass (CRT)", "Plastics", "Metals"],
        "recycling_method": "Only certified e-waste recyclers with CRT/LCD handling capability. Do NOT landfill.",
        "environmental_impact": "CRT monitors contain several pounds of lead glass. LCD screens may contain mercury in backlight tubes.",
        "safety_precautions": [
            "CRT screens are extremely heavy — use proper lifting technique.",
            "Never break the screen — mercury and lead exposure risk.",
            "Transport upright to avoid internal damage.",
            "Only give to licensed e-waste handler."
        ],
        "recyclable_materials": ["Glass", "Copper", "Aluminum", "Steel", "Plastic"],
        "icon": "🖥️"
    },
    "Other E-Waste": {
        "hazard_level": "Medium",
        "hazard_color": "warning",
        "materials": ["Various metals", "Plastics", "Electronic components"],
        "recycling_method": "Bring to your nearest certified e-waste collection center for proper sorting and disposal.",
        "environmental_impact": "Unclassified e-waste may contain multiple hazardous substances. Always prefer certified recycling over landfill.",
        "safety_precautions": [
            "Do not attempt to disassemble unless qualified.",
            "Store away from children.",
            "Never dispose in regular household waste.",
            "Contact local e-waste authority for guidance."
        ],
        "recyclable_materials": ["Metals", "Plastics", "Glass"],
        "icon": "♻️"
    }
}

# ── CNN Model (lazy-load) ──────────────────────────────────────────────────────

_model = None
CATEGORIES = [
    "Battery", "PCB", "Mobile Phone", "Laptop", "Charger",
    "Cable", "Keyboard", "Mouse", "Monitor", "Other E-Waste"
]

def get_model():
    """Load the Keras model once, then cache it."""
    global _model
    if _model is None:
        model_path = os.path.join(os.path.dirname(__file__), 'model.h5')
        if os.path.exists(model_path):
            try:
                import tensorflow as tf
                _model = tf.keras.models.load_model(model_path)
                print("[INFO] Model loaded from model.h5")
            except Exception as e:
                print(f"[WARN] Could not load model.h5: {e}")
    return _model


def classify_image(image_path: str):
    """
    Classify an uploaded e-waste image.
    Returns (category, confidence).
    Falls back to a deterministic demo result if the model is unavailable.
    """
    model = get_model()
    if model:
        try:
            img = Image.open(image_path).convert('RGB').resize((224, 224))
            arr = np.array(img, dtype=np.float32) / 255.0
            arr = np.expand_dims(arr, 0)
            preds = model.predict(arr, verbose=0)[0]
            idx = int(np.argmax(preds))
            return CATEGORIES[idx], float(preds[idx])
        except Exception as e:
            print(f"[WARN] Inference error: {e}")

    # ── Demo fallback: derive category from image pixel statistics ──
    try:
        img = Image.open(image_path).convert('RGB').resize((64, 64))
        arr = np.array(img)
        mean_r, mean_g, mean_b = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
        brightness = (mean_r + mean_g + mean_b) / 3
        idx = int(brightness) % len(CATEGORIES)
        confidence = 0.60 + (int(mean_r) % 30) / 100
        return CATEGORIES[idx], min(confidence, 0.95)
    except Exception:
        return "Other E-Waste", 0.60


# ── Helpers ────────────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def haversine(lat1, lon1, lat2, lon2) -> float:
    """Return distance in km between two lat/lon points."""
    R = 6371
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = math.sin(d_lat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lon / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


def seed_recycling_centers():
    """Insert sample recycling centers if the table is empty."""
    if RecyclingCenter.query.count() > 0:
        return
    centers = [
        RecyclingCenter(name="GreenCycle E-Waste Hub", address="12, Anna Salai", city="Chennai",
                        state="Tamil Nadu", phone="+91-44-2345-6789", email="info@greencycle.in",
                        latitude=13.0827, longitude=80.2707, accepts="Battery,PCB,Mobile Phone,Laptop,Monitor",
                        website="https://greencycle.example.in"),
        RecyclingCenter(name="E-Reclaim Center", address="45, MG Road", city="Bengaluru",
                        state="Karnataka", phone="+91-80-2567-8901", email="contact@ereclaim.in",
                        latitude=12.9716, longitude=77.5946, accepts="Battery,Charger,Cable,Keyboard,Mouse",
                        website="https://ereclaim.example.in"),
        RecyclingCenter(name="TechRecycle India", address="78, Baner Road", city="Pune",
                        state="Maharashtra", phone="+91-20-2789-0123", email="hello@techrecycle.in",
                        latitude=18.5204, longitude=73.8567, accepts="Laptop,Mobile Phone,PCB,Monitor",
                        website="https://techrecycle.example.in"),
        RecyclingCenter(name="Saahas Zero Waste", address="22, Koramangala", city="Bengaluru",
                        state="Karnataka", phone="+91-80-4112-3456", email="ewaste@saahas.org",
                        latitude=12.9352, longitude=77.6245, accepts="Battery,PCB,Mobile Phone,Laptop,Charger,Cable",
                        website="https://saahas.example.org"),
        RecyclingCenter(name="Attero Recycling", address="Plot 9, Industrial Area Phase II", city="Noida",
                        state="Uttar Pradesh", phone="+91-120-4567-890", email="info@attero.in",
                        latitude=28.5355, longitude=77.3910, accepts="Battery,Monitor,PCB,Laptop",
                        website="https://attero.example.in"),
        RecyclingCenter(name="Earth Sense Recycle", address="32, Guindy Industrial Estate", city="Chennai",
                        state="Tamil Nadu", phone="+91-44-4321-0987", email="ewaste@earthsense.in",
                        latitude=13.0067, longitude=80.2206, accepts="Keyboard,Mouse,Cable,Charger,Other E-Waste",
                        website="https://earthsense.example.in"),
        RecyclingCenter(name="Coimbatore E-Waste", address="15, Avinashi Road", city="Coimbatore",
                        state="Tamil Nadu", phone="+91-422-2345-678", email="info@cbeewaste.in",
                        latitude=11.0168, longitude=76.9558, accepts="Battery,Mobile Phone,Laptop,PCB,Monitor",
                        website="https://cbeewaste.example.in"),
        RecyclingCenter(name="HyRec Solutions", address="8, Hitech City", city="Hyderabad",
                        state="Telangana", phone="+91-40-6789-0123", email="contact@hyrec.in",
                        latitude=17.4474, longitude=78.3762, accepts="Battery,PCB,Mobile Phone,Laptop,Monitor,Cable",
                        website="https://hyrec.example.in"),
    ]
    db.session.bulk_save_objects(centers)
    db.session.commit()
    print("[INFO] Recycling centers seeded.")


# ── Auth Routes ────────────────────────────────────────────────────────────────

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email    = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        confirm  = request.form.get('confirm_password', '')

        if not all([username, email, password, confirm]):
            flash('All fields are required.', 'danger')
        elif password != confirm:
            flash('Passwords do not match.', 'danger')
        elif len(password) < 6:
            flash('Password must be at least 6 characters.', 'danger')
        elif User.query.filter_by(username=username).first():
            flash('Username already taken.', 'danger')
        elif User.query.filter_by(email=email).first():
            flash('Email already registered.', 'danger')
        else:
            hashed = bcrypt.generate_password_hash(password).decode('utf-8')
            user = User(username=username, email=email, password=hashed)
            db.session.add(user)
            db.session.commit()
            flash('Account created! Please log in.', 'success')
            return redirect(url_for('login'))
    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        email    = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        user     = User.query.filter_by(email=email).first()
        if user and bcrypt.check_password_hash(user.password, password):
            login_user(user)
            flash(f'Welcome back, {user.username}!', 'success')
            return redirect(url_for('dashboard'))
        flash('Invalid email or password.', 'danger')
    return render_template('login.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))


# ── Dashboard ──────────────────────────────────────────────────────────────────

@app.route('/')
@app.route('/dashboard')
@login_required
def dashboard():
    all_uploads = Upload.query.filter_by(user_id=current_user.id).all()
    total       = len(all_uploads)
    classified  = sum(1 for u in all_uploads if u.category)
    recent      = sorted(all_uploads, key=lambda u: u.uploaded_at, reverse=True)[:5]

    # Category distribution
    cat_counts = {}
    for u in all_uploads:
        if u.category:
            cat_counts[u.category] = cat_counts.get(u.category, 0) + 1

    return render_template(
        'dashboard.html',
        total=total, classified=classified,
        recent=recent, cat_counts=cat_counts
    )


# ── Upload & Classify ──────────────────────────────────────────────────────────

@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        if 'image' not in request.files:
            flash('No file part in the request.', 'danger')
            return redirect(request.url)

        file = request.files['image']
        if file.filename == '':
            flash('No file selected.', 'danger')
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash('Only JPG, JPEG, and PNG files are allowed.', 'danger')
            return redirect(request.url)

        # Save with a unique name to avoid conflicts
        ext      = file.filename.rsplit('.', 1)[1].lower()
        unique   = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique)
        file.save(filepath)

        # Classify
        category, confidence = classify_image(filepath)
        rec_data = RECYCLING_DATA.get(category, RECYCLING_DATA["Other E-Waste"])

        # Persist to DB
        record = Upload(
            user_id       = current_user.id,
            filename      = unique,
            original_name = secure_filename(file.filename),
            category      = category,
            confidence    = round(confidence * 100, 1),
            hazard_level  = rec_data['hazard_level'],
            recommendation= json.dumps(rec_data)
        )
        db.session.add(record)
        db.session.commit()

        flash('Image classified successfully!', 'success')
        return redirect(url_for('result', upload_id=record.id))

    return render_template('upload.html')


@app.route('/result/<int:upload_id>')
@login_required
def result(upload_id):
    record = Upload.query.get_or_404(upload_id)
    if record.user_id != current_user.id:
        flash('Access denied.', 'danger')
        return redirect(url_for('dashboard'))

    rec_data = json.loads(record.recommendation) if record.recommendation else {}
    return render_template('result.html', record=record, rec=rec_data)


# ── History ────────────────────────────────────────────────────────────────────

@app.route('/history')
@login_required
def history():
    page    = request.args.get('page', 1, type=int)
    uploads = (Upload.query
               .filter_by(user_id=current_user.id)
               .order_by(Upload.uploaded_at.desc())
               .paginate(page=page, per_page=10, error_out=False))
    return render_template('history.html', uploads=uploads)


# ── Recycling Centers ──────────────────────────────────────────────────────────

@app.route('/centers')
@login_required
def centers():
    """Show all recycling centers. If lat/lon provided, sort by distance."""
    lat = request.args.get('lat', type=float)
    lon = request.args.get('lon', type=float)
    all_centers = RecyclingCenter.query.all()
    if lat and lon:
        for c in all_centers:
            if c.latitude and c.longitude:
                c.distance = round(haversine(lat, lon, c.latitude, c.longitude), 1)
            else:
                c.distance = None
        all_centers = sorted(all_centers, key=lambda c: (c.distance is None, c.distance or 0))
    return render_template('centers.html', centers=all_centers, user_lat=lat, user_lon=lon)


@app.route('/api/centers')
@login_required
def api_centers():
    """JSON endpoint for nearest centers (used by JS geolocation)."""
    lat = request.args.get('lat', type=float)
    lon = request.args.get('lon', type=float)
    all_centers = RecyclingCenter.query.all()
    result = []
    for c in all_centers:
        dist = None
        if lat and lon and c.latitude and c.longitude:
            dist = round(haversine(lat, lon, c.latitude, c.longitude), 1)
        result.append({
            'id': c.id, 'name': c.name, 'address': c.address,
            'city': c.city, 'state': c.state, 'phone': c.phone,
            'email': c.email, 'accepts': c.accepts,
            'website': c.website, 'distance': dist
        })
    result.sort(key=lambda x: (x['distance'] is None, x['distance'] or 0))
    return jsonify(result[:5])


# ── Dashboard Stats API ────────────────────────────────────────────────────────

@app.route('/api/stats')
@login_required
def api_stats():
    uploads = Upload.query.filter_by(user_id=current_user.id).all()
    cat_counts = {}
    for u in uploads:
        if u.category:
            cat_counts[u.category] = cat_counts.get(u.category, 0) + 1
    return jsonify({
        'total': len(uploads),
        'classified': sum(1 for u in uploads if u.category),
        'categories': cat_counts
    })


# ── Entry Point ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        seed_recycling_centers()
        print("[INFO] Database ready.")
    app.run(debug=True, port=5000)
