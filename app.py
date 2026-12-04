import json

import numpy as np
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from local_gan.model import generate, networks
from PIL import Image

REPO = "muhamedkhaleed/fashion-dcgan"

st.set_page_config(page_title="Fashion DCGAN", layout="centered")
st.title("DCGAN garment generator")
st.write(
    "A 64x64 DCGAN trained from scratch on Fashion-MNIST garments. Press the button to sample new images "
    "from the trained generator. Code: [image-generation-gan](https://github.com/MuhaamedKhaleed/image-generation-gan). "
    f"Weights: [{REPO}](https://huggingface.co/{REPO})."
)
st.warning(
    "Honest limits: a plain DCGAN, one seed, one training run, garments only (not faces, not photos). Some samples "
    "are blobby or wrong. FID is measured against Fashion-MNIST and is far from real-vs-real (2.8), so this is a "
    "learning project, not a state-of-the-art generator. Fashion-MNIST is MIT-licensed (Zalando SE, 2017)."
)


@st.cache_resource(show_spinner="Loading generator...")
def load():
    data = torch.load(hf_hub_download(REPO, "generator.pt"), map_location="cpu", weights_only=True)
    g, _ = networks(int(data["latent"]), int(data["width"]))
    g.load_state_dict(data["generator"])
    return g, int(data["latent"])


@st.cache_data(show_spinner=False)
def report():
    return json.load(open(hf_hub_download(REPO, "report.json")))


g, latent = load()
seed = st.number_input("Seed", 0, 10**6, 42)
if st.button("Generate 16 new garments") or "first" not in st.session_state:
    st.session_state["first"] = True
    torch.manual_seed(int(seed))
    imgs = generate(g, torch.randn(16, latent, 1, 1))
    px = ((imgs.clamp(-1, 1).numpy().transpose(0, 2, 3, 1) + 1) * 127.5).round().astype(np.uint8)
    rows = [np.concatenate(list(px[r * 4:(r + 1) * 4]), axis=1) for r in range(4)]
    st.image(Image.fromarray(np.concatenate(rows, axis=0)).resize((512, 512), Image.NEAREST),
             caption=f"16 samples, seed {int(seed)}")

with st.expander("Training evidence (FID per epoch, lower is better)"):
    rep = report()
    fid = rep.get("fid", {})
    st.write(f"Best FID {min(r['fid'] for r in fid.get('by_epoch', [{'fid': float('nan')}]))} (epoch {rep.get('best_fid_epoch')}, the saved generator). "
             f"Real vs real floor: {fid.get('floor_real_vs_real')}. The score is noisy between epochs, so this is a single best-measured checkpoint, not a steady trend. {fid.get('note', '')}")
    st.line_chart({"FID by measured epoch": [r["fid"] for r in fid.get("by_epoch", [])]})
try:
    st.image(hf_hub_download(REPO, "evidence-grid.png"), caption="Top: real data. Below: generated samples over training.")
except Exception:
    pass
