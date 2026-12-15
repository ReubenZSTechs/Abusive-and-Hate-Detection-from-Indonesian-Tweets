import re
import html

import torch
import streamlit as st
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

PRETRAINED = "indobenchmark/indobert-base-p1"
MODEL_PATH = "./models/custom_model_seed54.pt"   # taruh di folder yang sama dengan app.py
CATEGORIES = ["Agama", "Ras/Etnis", "Fisik", "Gender", "Lainnya"]
JOINT = [("Individual", "Weak"), ("Individual", "Strong"), ("Group", "Moderate"), ("Group", "Strong")]


# ---------- Preprocessing (sama dengan TweetCleaner() di notebook, tanpa slang) ----------
def clean_text(text, max_repeat=2, max_user_run=3):
    text = str(text)
    text = re.sub(r'[^\x00-\x7f]+', ' ', text)
    text = re.sub(r'\\x[0-9a-fA-F]{2}', ' ', text)
    text = re.sub(r'\\u[0-9a-fA-F]{4}', lambda m: m.group().encode('ascii').decode('unicode_escape'), text)
    text = text.encode('utf-16', 'surrogatepass').decode('utf-16', errors='ignore')
    text = re.sub(r'\\[nrt]', ' ', text)
    text = html.unescape(text)
    text = text.replace('\\', ' ').strip()
    if text.endswith("'"):
        text = text[:-1]
    text = re.sub(r'https?://\S+|www\.\S+', ' URL ', text)
    text = re.sub(r'@\w+', ' USER ', text)
    text = re.sub(r'^RT\s*:?\s*', '', text)
    text = re.sub(r'#(\w+)', r' \1 ', text)
    text = re.sub(r'([^\W\d_])\1{2,}', lambda m: m.group(1) * max_repeat, text)
    text = re.sub(r'([!?])\1+', r'\1', text)
    text = re.sub(r'\.{2,}', '...', text)
    text = text.lower()
    text = re.sub(r'(?:\buser\b[\s,.;:]*){%d,}' % (max_user_run + 1), ' '.join(['user'] * max_user_run) + ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


# ---------- Arsitektur CustomModel (nama atribut harus sama agar state_dict cocok) ----------
class GroupAttentionPool(nn.Module):
    def __init__(self, hidden, n_groups):
        super().__init__()
        self.query = nn.Parameter(torch.randn(n_groups, hidden) * 0.02)
        self.key = nn.Linear(hidden, hidden)

    def forward(self, H, mask):
        scores = torch.einsum("btd,gd->bgt", self.key(H), self.query) / H.size(-1) ** 0.5
        scores = scores.masked_fill(~mask.bool()[:, None, :], torch.finfo(scores.dtype).min)
        return torch.einsum("bgt,btd->bgd", scores.softmax(-1), H)


def make_mlp(in_dim, out_dim, p):
    return nn.Sequential(
        nn.Linear(in_dim, p['hidden_dim_1']), nn.ReLU(), nn.Dropout(p['dropout_1']),
        nn.Linear(p['hidden_dim_1'], p['hidden_dim_2']), nn.ReLU(), nn.Dropout(p['dropout_2']),
        nn.Linear(p['hidden_dim_2'], p['hidden_dim_3']), nn.ReLU(), nn.Dropout(p['dropout_3']),
        nn.Linear(p['hidden_dim_3'], out_dim),
    )


class CustomModel(nn.Module):
    def __init__(self, p, encoder):
        super().__init__()
        self.enc_model = encoder
        h = encoder.config.hidden_size
        self.pool = GroupAttentionPool(h, 3)
        self.hs_ab_head = make_mlp(2 * h, 2, p)
        self.joint_head = make_mlp(2 * h, 4, p)
        self.cat_head = make_mlp(2 * h, 5, p)
        self.use_hs_gate = bool(p['use_hs_gate'])
        if self.use_hs_gate:
            self.gate_layer = make_mlp(2 * h, 2 * h, p)
        self.log_vars = nn.Parameter(torch.zeros(3))

    def forward(self, input_ids, attn_mask):
        H = self.enc_model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
        pooled = self.pool(H, attn_mask)
        cls = H[:, :1].expand(-1, pooled.size(1), -1)
        z = torch.cat([pooled, cls], dim=-1)
        z_hs, z_joint, z_cat = z[:, 0], z[:, 1], z[:, 2]
        if self.use_hs_gate:
            g = torch.sigmoid(self.gate_layer(z_hs))
            z_joint, z_cat = z_joint * g, z_cat * g
        return torch.cat([self.hs_ab_head(z_hs), self.joint_head(z_joint), self.cat_head(z_cat)], dim=-1)


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED)
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    encoder = AutoModel.from_config(AutoConfig.from_pretrained(PRETRAINED))  # bobot diisi dari checkpoint
    model = CustomModel(ckpt["params"], encoder)
    model.load_state_dict(ckpt["state_dict"])
    return tokenizer, model.eval()


@torch.no_grad()
def predict(text, tokenizer, model, threshold=0.5):
    enc = tokenizer([clean_text(text)], truncation=True, max_length=128, return_tensors="pt")
    out = model(enc["input_ids"], enc["attention_mask"])[0]
    p_hs, p_ab = torch.sigmoid(out[0]).item(), torch.sigmoid(out[1]).item()
    joint = out[2:6].argmax().item()
    p_cat = torch.sigmoid(out[6:11])
    cats = p_cat > threshold
    cats[p_cat.argmax()] = True   # HS minimal punya 1 kategori
    return {
        "hs": p_hs > threshold, "p_hs": p_hs,
        "abusive": p_ab > threshold, "p_ab": p_ab,
        "target": JOINT[joint][0], "level": JOINT[joint][1],
        "categories": [c for c, on in zip(CATEGORIES, cats) if on],
    }


# ---------- UI ----------
st.title("Deteksi Ujaran Kebencian & Bahasa Kasar")
text = st.text_area("Masukkan teks tweet:", height=120)

if st.button("Klasifikasi") and text.strip():
    tokenizer, model = load_model()
    r = predict(text, tokenizer, model)

    st.write(f"**Hate Speech:** {'Ya' if r['hs'] else 'Tidak'} ({r['p_hs']:.1%})")
    st.write(f"**Abusive:** {'Ya' if r['abusive'] else 'Tidak'} ({r['p_ab']:.1%})")
    if r["hs"]:
        st.write(f"**Target:** {r['target']}")
        st.write(f"**Kategori:** {', '.join(r['categories'])}")
        st.write(f"**Tingkat keparahan:** {r['level']}")