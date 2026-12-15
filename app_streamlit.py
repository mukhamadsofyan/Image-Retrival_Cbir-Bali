"""Tapel: aplikasi pencarian topeng Bali berbasis isi citra (CBIR).
Jalankan dari folder TuBes:  streamlit run app_streamlit.py
Logika pencarian ada di cbir_engine.py; file ini berisi tampilan, penjelasan, dan visualisasi."""
import hashlib
import inspect
import json
import os
import random
from base64 import b64encode
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as pgo
import streamlit as st
import streamlit.components.v1 as components
from skimage import exposure
from skimage.feature import hog, local_binary_pattern

from cbir_engine import BLOCKS, CBIRModel, decode_image, preprocess

BASE = Path(__file__).parent
TOP_K = 10
INK, LINE, MUTE = "#1F1A1D", "#E8E0E2", "#6A6166"
MAROON, GOLD, TEAL, BLUE, LAV, BRICK, SAGE = "#6E1B30", "#E0A526", "#1FA29A", "#3B7DD8", "#8A5CD0", "#C2412D", "#A8A0A4"
GROUP_COLOR = {"Warna": GOLD, "Garis (HOG)": BLUE, "Siluet (Hu)": LAV, "Tekstur (LBP)": TEAL}
GROUPS = {"Warna": ["hsv"], "Garis (HOG)": ["hog"], "Siluet (Hu)": ["hu"], "Tekstur (LBP)": ["lbp"]}
BLOCK_NAME = {"hsv": "Warna (HSV)", "hog": "Garis dan kontur (HOG)", "hu": "Siluet (Hu Moments)", "lbp": "Pola permukaan (LBP)"}
CLASS_COLORS = ["#E0A526", "#3B7DD8", "#8A5CD0", "#C2412D", "#1FA29A", "#D6457A", "#6E1B30", "#7A8F3C",
                "#E58A2B", "#4F5D75", "#B5838D", "#2A9D8F", "#9C6644"]
CARD_COLORS = [("#E0A526", "#FBF1D9"), ("#3B7DD8", "#E4EEFB"), ("#8A5CD0", "#EEE7FA"),
               ("#1FA29A", "#DDF3F1"), ("#D6457A", "#FBE4EC"), ("#6E1B30", "#F3E1E6")]
SCEN_NAMES = {"s2b_praproses_otomatis": "Potong otomatis (seperti unggahan pengguna)",
              "s2_praproses_penuh": "Potong menurut anotasi"}
PAGES = ["Beranda", "Pencarian", "Jenis", "Cara Kerja", "Riset", "Kontak"]
DESC = {
    "Topeng Tua": "Tokoh lelaki tua dalam pertunjukan topeng. Wajahnya keriput dan sering digambarkan ompong, geraknya pelan dan penuh kebijaksanaan.",
    "Topeng Penasar": "Abdi atau punakawan yang menerjemahkan dan membawa jalan cerita. Wajahnya sederhana dan ekspresif.",
    "Topeng Sidakarya": "Topeng penutup yang dipercaya menyempurnakan sebuah upacara. Biasanya berwajah putih dengan mata kecil dan gigi besar.",
    "Topeng Dalem Arsa Wijaya": "Tokoh raja yang berwibawa, berwajah halus dan tenang.",
    "Topeng Telek": "Topeng tarian Telek yang halus dan anggun, sering dipasangkan dengan Jauk.",
    "Topeng Jauk Keras": "Topeng tari Jauk berkarakter gagah dan kasar, dengan mata melotot, kumis tebal, dan taring.",
    "Topeng Jauk Manis": "Topeng Jauk dengan wajah lebih halus dan manis, geraknya lebih lembut.",
    "Topeng Barong Ket": "Barong yang paling dikenal, berwujud makhluk mitologi mirip singa dan dipandang sebagai pelindung.",
    "Topeng Barong Macan": "Barong berwujud harimau.",
    "Topeng Barong Bangkung": "Barong berwujud babi hutan.",
}

st.set_page_config(page_title="Tapel | Pindai Topeng Bali", page_icon="🎭", layout="wide", initial_sidebar_state="collapsed")


def _full(fn):
    return {"width": "stretch"} if "width" in inspect.signature(fn).parameters else {"use_container_width": True}


FULL_BTN, FULL_PLOT = _full(st.button), _full(st.plotly_chart)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Schibsted+Grotesk:wght@400;500;600;700&display=swap');
:root{--m:#6E1B30;--m2:#8C2640;--md:#43101F;--gold:#F2C14E;--ink:#1F1A1D;--mute:#6A6166;--line:#E8E0E2;--soft:#F8F3F3;
--px:max(1.2rem,calc((100% - 1180px)/2))}
html,body,[class*="css"],.stApp{font-family:'Schibsted Grotesk',system-ui,sans-serif;color:var(--ink)}
.stApp{background:#fff;overflow-x:hidden}
#MainMenu,footer,header[data-testid="stHeader"],section[data-testid="stSidebar"],[data-testid="collapsedControl"],[data-testid="stToolbar"]{display:none!important}
.block-container,[data-testid="stMainBlockContainer"]{max-width:100%!important;padding:0!important}
.block-container>div[data-testid="stVerticalBlock"],[data-testid="stMainBlockContainer"]>div[data-testid="stVerticalBlock"]{gap:0!important}
.disp,.sect,.ch .t,.ph .tt,.hero-h{font-family:'Bricolage Grotesque','Schibsted Grotesk',sans-serif;font-weight:800;letter-spacing:-.02em}

/* ---------- header: logo kiri, menu tengah, tombol pil kanan ---------- */
/* sticky dipasang di pembungkus Streamlit; kalau hanya di .st-key-topbar, header ikut tergulung */
[data-testid="stLayoutWrapper"]:has(>.st-key-topbar){position:sticky;top:0;z-index:999}
.st-key-topbar{position:sticky;top:0;z-index:999;background:#6E1B30;padding:1.1rem clamp(1.2rem,6vw,9rem);min-height:98px;display:flex;align-items:center;box-shadow:0 2px 12px rgba(67,16,31,.3)}
.st-key-topbar>div{width:100%}
.st-key-topbar [data-testid="stHorizontalBlock"]{width:100%;align-items:center;flex-wrap:nowrap;gap:.3rem}
.st-key-topbar [data-testid="stElementContainer"],.st-key-topbar .stButton{margin:0!important}
.st-key-topbar [data-testid="stColumn"]{display:flex;flex-direction:column;justify-content:center}
.brand{display:flex;flex-direction:row;align-items:center;gap:.75rem}
.brand svg{width:46px;height:46px;flex:none}
.brand>div{display:flex;flex-direction:column;line-height:1}
.brand b{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:1.95rem;color:#fff;letter-spacing:-.01em}
.brand small{font-size:.58rem;letter-spacing:.28em;font-weight:700;color:#fff;margin-top:.35rem}
.st-key-topbar .stButton{display:flex;justify-content:center}
.st-key-topbar .stButton>button{background:transparent!important;border:0!important;border-radius:10px!important;box-shadow:none!important;
  padding:.85rem .6rem!important;min-height:0;width:100%;position:relative;transition:background .2s}
.st-key-topbar .stButton>button p{color:#fff!important;font-weight:700;font-size:1.02rem;white-space:nowrap}
.st-key-topbar .stButton>button:hover{background:rgba(255,255,255,.16)!important}
.st-key-topbar .stButton>button:after{content:"";position:absolute;left:0;right:0;bottom:-.15rem;height:3px;border-radius:2px;background:#fff;transform:scaleX(0);transition:transform .25s ease}
.st-key-topbar .stButton>button[kind="primary"]:after,.st-key-topbar .stButton>button[data-testid="stBaseButton-primary"]:after{transform:scaleX(1)}
.st-key-topbar .st-key-nav_cta .stButton>button{background:#fff!important;border-radius:999px!important;padding:.85rem 1.6rem!important}
.st-key-topbar .st-key-nav_cta .stButton>button p{color:#6E1B30!important}
.st-key-topbar .st-key-nav_cta .stButton>button:hover{background:#F8E9ED!important}
.st-key-topbar .st-key-nav_cta .stButton>button:after{display:none}

/* ---------- tombol ---------- */
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:700;padding:.55rem 1.1rem;border:1px solid var(--line);background:#fff;color:var(--ink)}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--m);color:var(--m)}
.stButton>button[kind="primary"],button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-primaryFormSubmit"]{background:var(--m);color:#fff;border-color:var(--m)}
button[data-testid="stBaseButton-primaryFormSubmit"]:hover{background:var(--m2);border-color:var(--m2);color:#fff}
button[data-testid="stBaseButton-primaryFormSubmit"] p{color:#fff}
.stButton>button[kind="primary"]:hover,button[data-testid="stBaseButton-primary"]:hover{background:var(--m2);color:#fff;border-color:var(--m2)}
.stButton>button[kind="primary"] p,button[data-testid="stBaseButton-primary"] p{color:#fff}
.st-key-hero button[kind="primary"],.st-key-hero button[data-testid="stBaseButton-primary"]{background:#fff!important;border:0!important;border-radius:999px!important;padding:.65rem 1.5rem!important}
.st-key-hero button[kind="primary"] p,.st-key-hero button[data-testid="stBaseButton-primary"] p{color:var(--m)!important}
.st-key-hero button[kind="secondary"],.st-key-hero button[data-testid="stBaseButton-secondary"]{background:transparent!important;border:1.5px solid rgba(255,255,255,.7)!important;border-radius:999px!important;padding:.65rem 1.5rem!important}
.st-key-hero button[kind="secondary"] p,.st-key-hero button[data-testid="stBaseButton-secondary"] p{color:#fff!important}
.st-key-cta button{background:var(--gold)!important;border:0!important;border-radius:999px!important;padding:.7rem 1.6rem!important}
.st-key-cta button p{color:#3A1220!important}

/* ---------- hero ---------- */
.st-key-hero{background:radial-gradient(700px 380px at 82% 25%,rgba(242,193,78,.18),transparent 62%),linear-gradient(160deg,#5A1527 0%,#7C2139 100%);
  padding:3.4rem var(--px) 5.6rem;border-bottom-left-radius:50% 70px;border-bottom-right-radius:50% 70px}
.ey{font-size:.78rem;letter-spacing:.18em;font-weight:700;color:var(--gold)}
.hero-h{font-size:clamp(2.4rem,4.8vw,3.9rem);line-height:1.05;color:#fff!important;margin:.8rem 0 1rem}
.hero-h span{display:block;color:var(--gold)!important}
.hero-p{color:#EBD9DE!important;font-size:1.08rem;line-height:1.65;max-width:48ch;margin:0 0 1.5rem}
.vis-wrap{position:relative;height:440px;display:flex;align-items:center;justify-content:center}
.vis-circle{position:absolute;width:380px;height:380px;border-radius:50%;background:radial-gradient(circle at 35% 28%,#FFE59A,#F2C14E 55%,#D49A2B);box-shadow:0 0 0 16px rgba(242,193,78,.16),0 0 0 36px rgba(242,193,78,.07)}
.vis-mask{position:relative;width:255px;z-index:2;filter:drop-shadow(0 16px 20px rgba(67,16,31,.35))}
.lens{position:absolute;right:7%;bottom:3%;width:168px;height:168px;border-radius:50%;border:9px solid #fff;background-size:cover;background-position:center;box-shadow:0 14px 34px rgba(0,0,0,.4);z-index:3}
.lens:after{content:"";position:absolute;width:17px;height:92px;background:#fff;border-radius:9px;right:-24px;bottom:-66px;transform:rotate(-40deg)}
.chip{position:absolute;z-index:4;background:#fff;color:var(--ink);padding:.42rem .85rem;border-radius:999px;font-size:.82rem;font-weight:700;box-shadow:0 8px 22px rgba(0,0,0,.28);display:flex;align-items:center;gap:.4rem}
.chip i{width:9px;height:9px;border-radius:50%;display:block}
.facts{display:flex;gap:2.2rem;flex-wrap:wrap;margin-top:1.8rem}
.facts b{display:block;font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:1.9rem;color:#fff!important}
.facts span{color:#D9BFC6!important;font-size:.85rem}

/* ---------- band halaman dalam ---------- */
.st-key-pagehead{background:linear-gradient(160deg,#43101F,#7C2139);padding:3rem var(--px) 3.1rem;text-align:center}
.ph{text-align:center}
.ph .ey{display:block}
.ph .tt{font-size:clamp(2rem,4vw,3rem);color:#fff;margin:.5rem 0 .6rem;line-height:1.1}
.ph .ss{color:#EBD9DE;font-size:1.05rem;max-width:62ch;margin:0 auto;line-height:1.6}
.st-key-body{padding:2rem var(--px) 3.5rem;background:#fff}

/* ---------- seksi beranda ---------- */
[class*="st-key-sec_w"]{background:#fff;padding:4rem var(--px)}
[class*="st-key-sec_s"]{background:var(--soft);padding:4rem var(--px)}
.ch{text-align:center;max-width:720px;margin:0 auto 2.2rem}
.ch .ey{color:var(--m)}
.ch .t{font-size:clamp(1.8rem,3vw,2.5rem);margin:.5rem 0 .6rem;line-height:1.12}
.ch .s{color:var(--mute);font-size:1.02rem;line-height:1.65}
.icards{display:grid;grid-template-columns:repeat(3,1fr);gap:1.1rem}
.icard{background:#fff;border:1px solid var(--line);border-radius:18px;padding:1.4rem;box-shadow:0 6px 22px rgba(67,16,31,.06)}
.icon{width:48px;height:48px;border-radius:13px;background:var(--tint);color:var(--c);display:flex;align-items:center;justify-content:center;margin-bottom:1rem}
.icon svg{width:24px;height:24px;stroke:currentColor;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.icard b{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;font-size:1.15rem;display:block;margin-bottom:.35rem}
.icard p{color:var(--mute);font-size:.93rem;line-height:1.6;margin:0}
.fcards{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem}
.fc{background:#fff;border:1px solid var(--line);border-radius:18px;padding:1.1rem 1.1rem 1.3rem;border-top:5px solid var(--c);box-shadow:0 6px 22px rgba(67,16,31,.06)}
.fc .vis{height:84px;border-radius:12px;background:var(--tint);margin-bottom:1rem;overflow:hidden;display:flex;align-items:center;justify-content:center}
.fc .vis.pal5 i{flex:1;height:100%}
.fc .vis.dots{background:radial-gradient(circle,#1FA29A 1.8px,transparent 2.3px) 0 0/11px 11px,var(--tint)}
.fc b{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;font-size:1.1rem;display:block}
.fc small{color:var(--c);font-weight:700;font-size:.8rem}
.fc p{color:var(--mute);font-size:.9rem;line-height:1.55;margin:.4rem 0 0}
.ccards{display:grid;grid-template-columns:repeat(5,1fr);gap:1rem}
.cc{background:#fff;border:1px solid var(--line);border-top:5px solid var(--c);border-radius:16px;padding:.8rem;box-shadow:0 6px 22px rgba(67,16,31,.06)}
.cc .im{aspect-ratio:1/1;border-radius:10px;background:var(--tint);overflow:hidden;margin-bottom:.7rem}
.cc img{width:100%;height:100%;object-fit:cover;display:block}
.cc b{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;display:block;font-size:1rem;line-height:1.2}
.cc span{color:var(--mute);font-size:.82rem;line-height:1.45;display:block;margin-top:.25rem}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:.9rem;margin:.6rem 0 1rem}
.kpi{background:#fff;border:1px solid var(--line);border-left:5px solid var(--c,#6E1B30);border-radius:14px;padding:1rem 1.1rem;box-shadow:0 6px 22px rgba(67,16,31,.05)}
.kpi b{display:block;font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:2.2rem;color:var(--ink);line-height:1.1}
.kpi span{color:var(--ink);font-size:.92rem;display:block;margin-top:.3rem;font-weight:600}
.kpi small{color:var(--mute);font-size:.8rem;line-height:1.4;display:block;margin-top:.2rem}
.faqwrap{max-width:860px;margin:0 auto}
.st-key-cta{background:linear-gradient(120deg,#43101F,#7C2139);padding:3.4rem var(--px)}
.st-key-cta .cta-h{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:2rem;color:#fff!important;margin:0 0 .5rem;line-height:1.15}
.st-key-cta .cta-p{color:#EBD9DE!important;margin:0;font-size:1.02rem}
.st-key-footer{background:#2A0B15;padding:2.4rem var(--px) 1.6rem}
.foot{display:flex;justify-content:space-between;gap:2rem;flex-wrap:wrap;color:#CBB3BA;font-size:.88rem;line-height:1.7}
.foot b{color:#fff;font-family:'Bricolage Grotesque',sans-serif;font-size:1.3rem;display:block;margin-bottom:.3rem}
.foot .col{max-width:46ch}
.foot .copy{width:100%;border-top:1px solid #4A2230;padding-top:1rem;margin-top:.4rem;font-size:.8rem;color:#A78B94}
.poleng{height:10px;margin:0;background:conic-gradient(#0A0E18 25%,#8B93A3 0 50%,#0A0E18 0 75%,#fff 0) 0 0/20px 10px}

/* ---------- kontak ---------- */
.kcard{display:flex;gap:1rem;align-items:center;background:#fff;border:1px solid var(--line);border-radius:18px;padding:1.1rem 1.3rem;box-shadow:0 6px 22px rgba(67,16,31,.06);margin-bottom:.9rem;text-decoration:none!important}
.kcard .icon{margin:0;flex:none}
.kcard b{display:block;font-family:'Bricolage Grotesque',sans-serif;font-size:1.1rem;color:var(--ink)}
.kcard span,.kcard a{color:var(--mute);font-size:.92rem;word-break:break-all;text-decoration:none}
.kcard a:hover{color:var(--m)}
.maplink,.maplink:visited{display:inline-block;margin-top:.7rem;color:var(--m)!important;font-weight:700;font-size:.92rem;text-decoration:none!important}
.st-key-kform{background:#fff;border:1px solid var(--line);border-radius:20px;padding:1.6rem;box-shadow:0 6px 22px rgba(67,16,31,.06)}
.st-key-kform [data-testid="stForm"]{border:0;padding:0}
.st-key-kform input,.st-key-kform textarea{background:var(--soft)!important}
.devs{display:grid;grid-template-columns:repeat(3,1fr);gap:1.1rem}
.dev{background:#fff;border:1px solid var(--line);border-radius:18px;padding:1.6rem 1rem;text-align:center;box-shadow:0 6px 22px rgba(67,16,31,.06)}
.dev .av{width:66px;height:66px;border-radius:50%;margin:0 auto 1rem;background:var(--m);color:#fff;display:flex;align-items:center;justify-content:center;
  font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:1.3rem}
.dev b{display:block;font-family:'Bricolage Grotesque',sans-serif;font-size:1.1rem}
.dev span{color:var(--mute);font-size:.9rem}
@media (max-width:900px){.devs{grid-template-columns:1fr}}

/* ---------- komponen umum ---------- */
.sect{font-size:1.55rem;line-height:1.15;margin:2.2rem 0 .35rem;color:var(--ink)}
.sub{color:var(--mute);font-size:.98rem;line-height:1.65;margin:0 0 1.1rem;max-width:74ch}
.how{border-left:4px solid var(--gold);background:var(--soft);border-radius:0 12px 12px 0;padding:.85rem 1.1rem;color:#413A3E;font-size:.92rem;line-height:1.65;margin:.5rem 0 1rem}
.how b{color:var(--ink)}
.panel{background:#fff;border:1px solid var(--line);border-radius:16px;padding:1.1rem;height:100%;box-shadow:0 6px 22px rgba(67,16,31,.05)}
.panel h4{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;font-size:1.1rem;margin:0 0 .6rem;color:var(--ink)}
.pic{width:100%;aspect-ratio:1/1;object-fit:contain;background:#F3EEEE;border-radius:10px;display:block}
figure{margin:0}
figcaption,.cap{color:var(--mute);font-size:.82rem;line-height:1.5;margin-top:.45rem}
figcaption b{color:var(--ink);font-weight:700;display:block;font-size:.88rem}
.five{display:grid;grid-template-columns:repeat(5,1fr);gap:.8rem}
.pal{display:flex;height:34px;border-radius:8px;overflow:hidden;margin:.5rem 0 .4rem}
.pal i{display:block;height:100%}
.steps{display:grid;grid-template-columns:repeat(5,1fr);gap:.8rem;counter-reset:s}
.step{background:#fff;border:1px solid var(--line);border-radius:16px;padding:1.1rem;position:relative;box-shadow:0 6px 22px rgba(67,16,31,.05)}
.step:before{counter-increment:s;content:counter(s);display:flex;align-items:center;justify-content:center;width:30px;height:30px;border-radius:50%;background:var(--m);color:var(--gold);font-weight:800;font-size:.9rem;margin-bottom:.7rem}
.step:not(:last-child):after{content:"";position:absolute;right:-.62rem;top:2.3rem;width:.5rem;height:.5rem;border-top:2px solid var(--gold);border-right:2px solid var(--gold);transform:rotate(45deg)}
.step b{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;display:block;margin-bottom:.35rem;font-size:1.05rem}
.step span{color:#4A4348;font-size:.86rem;line-height:1.55}
.stepper{display:flex;gap:.5rem;margin:.2rem 0 1.1rem;flex-wrap:wrap}
.sp{display:flex;align-items:center;gap:.5rem;padding:.4rem .95rem .4rem .45rem;border-radius:999px;background:#fff;border:1px solid var(--line);color:var(--mute);font-size:.86rem;font-weight:700}
.sp b{display:flex;align-items:center;justify-content:center;width:22px;height:22px;border-radius:50%;background:var(--soft);font-size:.75rem}
.sp.on{color:var(--m);border-color:var(--m)}
.sp.on b{background:var(--m);color:var(--gold)}
.tips{display:grid;grid-template-columns:repeat(3,1fr);gap:.8rem;margin-top:1rem}
.tip{background:var(--soft);border-radius:14px;padding:1rem 1.1rem}
.tip b{display:block;margin-bottom:.2rem}
.tip span{color:var(--mute);font-size:.88rem;line-height:1.5}
.sumrow{display:grid;grid-template-columns:1.25fr 1fr 1fr;gap:1rem;margin:.4rem 0 1.2rem}
.sc{background:#fff;border:1px solid var(--line);border-radius:18px;padding:1.2rem 1.3rem;box-shadow:0 6px 22px rgba(67,16,31,.06)}
.sc.big{background:linear-gradient(150deg,#5A1527,#7C2139);border-color:#5A1527}
.sc .lb{color:var(--mute);font-size:.84rem;font-weight:700;margin-bottom:.3rem}
.sc.big .lb{color:var(--gold)}
.sc .vname{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:2rem;line-height:1.1;color:var(--ink)}
.sc.big .vname{color:#fff}
.conf{height:8px;background:var(--soft);border-radius:6px;margin:.8rem 0 .5rem;overflow:hidden}
.sc.big .conf{background:rgba(255,255,255,.2)}
.conf i{display:block;height:100%;background:var(--gold)}
.sc.big .cap{color:#EBD9DE}.sc.big .cap b{color:#fff}
.bestrow{display:flex;gap:.9rem;align-items:center}
.bestrow img{width:92px;height:92px;object-fit:contain;background:#F3EEEE;border-radius:12px}
.mk{background:#fff;border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:0 4px 16px rgba(67,16,31,.05)}
.mk.top{border-color:var(--gold);box-shadow:0 0 0 2px var(--gold)}
.mk-img{position:relative;aspect-ratio:1/1;background:#F3EEEE}
.mk-img img{width:100%;height:100%;object-fit:contain;display:block}
.mk-rank{position:absolute;left:8px;top:8px;background:var(--m);color:var(--gold);border-radius:999px;min-width:26px;height:26px;display:flex;align-items:center;justify-content:center;font-size:.8rem;font-weight:800}
.mk.top .mk-rank{background:var(--gold);color:#2A1A05}
.mk-body{padding:.65rem .75rem .75rem}
.mk-name{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;font-size:1rem;line-height:1.2;min-height:2.4em}
.mk-bar{height:4px;background:var(--soft);border-radius:4px;margin:.5rem 0 .35rem;overflow:hidden}
.mk-bar i{display:block;height:100%;background:var(--gold)}
.mk-score{color:var(--mute);font-size:.78rem;display:flex;justify-content:space-between;align-items:center;gap:.4rem}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:4px}
.bar{display:flex;height:10px;border-radius:5px;overflow:hidden;margin:.3rem 0 .5rem;background:var(--soft)}
.legend{display:flex;justify-content:space-between;color:var(--mute);font-size:.78rem;gap:.4rem}
table.t{width:100%;border-collapse:collapse;font-size:.9rem;background:#fff;border-radius:12px;overflow:hidden;border:1px solid var(--line)}
table.t th{text-align:left;color:#fff;background:var(--m);font-weight:700;padding:.65rem .8rem}
table.t td{padding:.65rem .8rem;border-bottom:1px solid var(--line);color:#413A3E;vertical-align:top}
.tag{border-radius:999px;padding:.1rem .6rem;font-size:.78rem;font-weight:700;white-space:nowrap}
.ok{background:#D9F0E4;color:#17613F}.no{background:#F7E6C4;color:#7B5410}
.stTabs [data-baseweb="tab-list"]{gap:.3rem;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{height:3rem;padding:0 1.1rem;font-weight:700}
.stTabs [aria-selected="true"]{color:var(--m)}
.stTabs [data-baseweb="tab-highlight"]{background:var(--m)}
[data-testid="stExpander"]{background:#fff;border:1px solid var(--line);border-radius:14px}
div[data-testid="stCheckbox"] label p{font-size:.85rem}
div[data-testid="stFileUploader"] section{background:var(--soft);border:2px dashed #CDB9BF;border-radius:18px;padding:2rem}
div[data-testid="stFileUploader"] section:hover{border-color:var(--m)}
@media (max-width:900px){.icards,.fcards,.steps,.kpis,.five,.ccards,.sumrow,.tips{grid-template-columns:1fr 1fr}.step:after{display:none!important}
  .vis-wrap{height:340px}.vis-circle{width:290px;height:290px}.vis-mask{width:190px}.lens{width:120px;height:120px}}
@media (max-width:560px){.icards,.fcards,.steps,.kpis,.five,.ccards,.sumrow,.tips{grid-template-columns:1fr}
  .st-key-topbar .stButton>button p{font-size:.85rem}}
/* ---------- animasi ---------- */
@keyframes up{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:none}}
@keyframes floaty{0%,100%{transform:translateY(0)}50%{transform:translateY(-12px)}}
@keyframes ring{0%,100%{box-shadow:0 0 0 16px rgba(242,193,78,.16),0 0 0 36px rgba(242,193,78,.07)}50%{box-shadow:0 0 0 24px rgba(242,193,78,.22),0 0 0 54px rgba(242,193,78,.05)}}
@keyframes slide{to{background-position:20px 0}}
.st-key-hero .ey{animation:up .7s both}
.hero-h{animation:up .8s .12s both}
.hero-p{animation:up .8s .24s both}
.facts{animation:up .8s .38s both}
.st-key-pagehead>*,.st-key-body>*{animation:up .5s backwards}
.vis-circle{animation:ring 5s ease-in-out infinite}
.vis-mask{animation:floaty 6s ease-in-out infinite}
.lens{animation:floaty 5s ease-in-out -2s infinite}
.chip{animation:floaty 4.5s ease-in-out infinite}
.chip:nth-of-type(2){animation-duration:5.2s;animation-delay:-1s}
.chip:nth-of-type(3){animation-duration:4.8s;animation-delay:-2s}
.chip:nth-of-type(4){animation-duration:5.6s;animation-delay:-3s}
.poleng{animation:slide 2.4s linear infinite}
.rv{opacity:0;transform:translateY(28px) scale(.97);transition:opacity .6s ease var(--d,0ms),transform .65s cubic-bezier(.2,.75,.25,1) var(--d,0ms)}
.rv.in{opacity:1;transform:none}
.rv.done{transition:transform .25s ease,box-shadow .25s ease,opacity .25s ease}
.icard.rv.done:hover,.fc.rv.done:hover,.cc.rv.done:hover,.kpi.rv.done:hover,.step.rv.done:hover,.sc.rv.done:hover,.mk.rv.done:hover{transform:translateY(-6px);box-shadow:0 16px 34px rgba(67,16,31,.16)}
.cc img{transition:transform .5s ease}.cc:hover img{transform:scale(1.06)}
.st-key-fx{height:0;overflow:hidden;margin:0;padding:0}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}.rv{opacity:1!important;transform:none!important}}
@media (max-width:1000px){
  .st-key-topbar{padding:1rem 1.4rem}
  .st-key-topbar .stButton>button{padding:.8rem .3rem!important}
  .st-key-topbar .stButton>button p{font-size:.92rem}
}
@media (max-width:820px){table.t{display:block;overflow-x:auto;white-space:normal}table.t td,table.t th{min-width:110px}.katex-display{overflow-x:auto;overflow-y:hidden}}
/* ---------- header di HP: baris 1 logo + tombol, baris 2 menu ---------- */
@media (max-width:820px){
  .st-key-topbar{padding:.7rem .9rem .5rem;min-height:0;display:block}
  .st-key-topbar [data-testid="stHorizontalBlock"]{flex-wrap:wrap!important;gap:.15rem .1rem!important;align-items:center}
  .st-key-topbar [data-testid="stColumn"]{min-width:0!important;width:auto!important;flex:1 1 calc(20% - .15rem)!important;order:3}
  .st-key-topbar [data-testid="stColumn"]:first-child{flex:1 1 calc(100% - 8.6rem)!important;order:1}
  .st-key-topbar [data-testid="stColumn"]:last-child{flex:0 0 8.4rem!important;order:2}
  .brand{gap:.5rem}.brand svg{width:36px;height:36px}.brand b{font-size:1.5rem}.brand small{font-size:.5rem;letter-spacing:.2em;margin-top:.28rem}
  .st-key-topbar .stButton>button{padding:.6rem .15rem!important;border-radius:8px!important}
  .st-key-topbar .stButton>button p{font-size:.78rem}
  .st-key-topbar .stButton>button:after{bottom:0}
  .st-key-topbar .st-key-nav_cta .stButton>button{padding:.6rem .8rem!important}
  .st-key-topbar .st-key-nav_cta .stButton>button p{font-size:.85rem}
}
/* ---------- animasi header ---------- */
@keyframes turun{from{opacity:0;transform:translateY(-14px)}to{opacity:1;transform:none}}
@keyframes goyang{0%,100%{transform:rotate(0)}25%{transform:rotate(-10deg)}60%{transform:rotate(8deg)}80%{transform:rotate(-3deg)}}
.st-key-topbar>*{animation:turun .6s cubic-bezier(.2,.75,.25,1) backwards}
.st-key-topbar{transition:padding .3s ease,min-height .3s ease,box-shadow .3s ease}
.brand svg{transition:width .3s ease,height .3s ease}
.st-key-topbar .brand:hover svg{animation:goyang .8s ease}
.st-key-topbar .stButton>button{transition:background .2s,transform .2s ease,box-shadow .2s ease}
.st-key-topbar .stButton>button:hover{transform:translateY(-2px)}
.st-key-topbar .stButton>button:active{transform:scale(.95)}
.st-key-topbar .stButton>button:hover:after{transform:scaleX(.5)}
.st-key-topbar .stButton>button[kind="primary"]:hover:after,.st-key-topbar .stButton>button[data-testid="stBaseButton-primary"]:hover:after{transform:scaleX(1)}
.st-key-topbar .st-key-nav_cta .stButton>button{overflow:hidden}
.st-key-topbar .st-key-nav_cta .stButton>button:hover{box-shadow:0 8px 20px rgba(0,0,0,.28)!important}
.st-key-topbar .st-key-nav_cta .stButton>button:before{content:"";position:absolute;top:0;bottom:0;left:-60%;width:40%;
  background:linear-gradient(100deg,transparent,rgba(242,193,78,.55),transparent);transform:skewX(-20deg);transition:left .5s ease}
.st-key-topbar .st-key-nav_cta .stButton>button:hover:before{left:130%}
/* saat halaman digulir, header mengecil */
body[data-gulir] .st-key-topbar{min-height:68px;padding-top:.45rem;padding-bottom:.45rem;box-shadow:0 2px 8px rgba(67,16,31,.25)}
body[data-gulir] .st-key-topbar .brand svg{width:36px;height:36px}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---- animasi tambahan dan tampilan hasil (dulu tapel_fx.py)
EXTRA_CSS = """
<style>
/* ======================= HERO: partikel, teks berkilau ======================= */
.st-key-hero{position:relative;overflow:hidden}
.st-key-hero>*{position:relative;z-index:1}
.st-key-hero:before,.st-key-hero:after{content:"";position:absolute;border-radius:50%;pointer-events:none;z-index:0}
.st-key-hero:before{width:320px;height:320px;left:-90px;top:-110px;background:radial-gradient(circle,rgba(242,193,78,.20),transparent 68%);animation:drift 14s ease-in-out infinite}
.st-key-hero:after{width:260px;height:260px;right:6%;bottom:12%;background:radial-gradient(circle,rgba(255,255,255,.10),transparent 68%);animation:drift 11s ease-in-out -4s infinite reverse}
@keyframes drift{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(40px,28px) scale(1.15)}}
.hero-h span{background:linear-gradient(100deg,#F2C14E 20%,#FFF1BF 45%,#F2C14E 70%);background-size:220% 100%;
  -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;color:transparent!important;animation:kilau 5s linear infinite}
@keyframes kilau{to{background-position:-220% 0}}
.chip{backdrop-filter:blur(4px)}
.chip i{animation:denyut 2s ease-in-out infinite}
@keyframes denyut{0%,100%{transform:scale(1);opacity:1}50%{transform:scale(1.5);opacity:.6}}

/* ======================= BILAH PROGRES GULIR ======================= */
#tapel-prog{position:fixed;left:0;top:0;height:3px;width:0;background:linear-gradient(90deg,#F2C14E,#fff,#F2C14E);z-index:1001;
  box-shadow:0 0 10px rgba(242,193,78,.8);transition:width .12s linear;pointer-events:none}

/* ======================= KARTU UMUM: sorot kursor + angkat ======================= */
.mk,.icard,.fc,.cc,.kpi{position:relative}
.icard:after,.fc:after,.cc:after,.kpi:after,.mk:after{content:"";position:absolute;inset:0;border-radius:inherit;pointer-events:none;opacity:0;transition:opacity .3s;
  background:radial-gradient(240px circle at var(--mx,50%) var(--my,50%),rgba(242,193,78,.22),transparent 70%)}
.icard:hover:after,.fc:hover:after,.cc:hover:after,.kpi:hover:after,.mk:hover:after{opacity:1}
.icon{transition:transform .35s cubic-bezier(.3,1.6,.5,1)}
.icard:hover .icon{transform:rotate(-8deg) scale(1.12)}
.fc .vis{transition:transform .35s ease}.fc:hover .vis{transform:scale(1.04)}
.fc .vis.pal5 i{transition:flex .35s ease}.fc .vis.pal5 i:hover{flex:2.2}
.dev .av{transition:transform .4s cubic-bezier(.3,1.6,.5,1)}.dev:hover .av{transform:scale(1.12) rotate(-6deg)}
.dev,.kcard{transition:transform .25s ease,box-shadow .25s ease}.dev:hover,.kcard:hover{transform:translateY(-5px);box-shadow:0 16px 34px rgba(67,16,31,.14)}

/* ======================= JUDUL BAGIAN ======================= */
.sect{position:relative;display:inline-block}
.sect:after{content:"";position:absolute;left:0;bottom:-6px;height:4px;width:46px;border-radius:3px;background:var(--gold);animation:garis .8s .2s cubic-bezier(.2,.75,.25,1) backwards}
@keyframes garis{from{width:0}}
.how{transition:transform .25s ease,box-shadow .25s ease}.how:hover{transform:translateX(4px);box-shadow:0 8px 22px rgba(67,16,31,.08)}

/* ======================= STEPPER ======================= */
.sp{transition:all .3s ease}
.sp.on b{box-shadow:0 0 0 0 rgba(110,27,48,.5)}
.sp.on:last-of-type b,.sp.on:nth-last-child(1) b{animation:ping 2s infinite}
@keyframes ping{70%{box-shadow:0 0 0 9px rgba(110,27,48,0)}100%{box-shadow:0 0 0 0 rgba(110,27,48,0)}}

/* ======================= UNGGAH FOTO ======================= */
div[data-testid="stFileUploader"] section{transition:transform .3s ease,border-color .3s,box-shadow .3s;animation:napas 3.2s ease-in-out infinite}
div[data-testid="stFileUploader"] section:hover{transform:translateY(-3px);box-shadow:0 14px 34px rgba(110,27,48,.14);animation:none}
@keyframes napas{0%,100%{border-color:#CDB9BF}50%{border-color:#6E1B30;box-shadow:0 0 0 6px rgba(110,27,48,.06)}}
.tip{transition:transform .25s ease,background .25s ease}.tip:hover{transform:translateY(-4px);background:#F3E1E6}

/* ======================= TIGA PANEL "CARA SISTEM MEMBACA" ======================= */
.five figure{position:relative;transition:transform .3s ease}
.five figure:hover{transform:translateY(-6px)}
.five .pic{box-shadow:0 8px 22px rgba(67,16,31,.10);transition:box-shadow .3s ease,transform .4s ease}
.five figure:hover .pic{box-shadow:0 16px 34px rgba(67,16,31,.22);transform:scale(1.03)}
.five.rv.in figure{animation:muncul .6s cubic-bezier(.2,.75,.25,1) backwards}
.five.rv.in figure:nth-child(2){animation-delay:.12s}.five.rv.in figure:nth-child(3){animation-delay:.24s}
.five.rv.in figure:nth-child(4){animation-delay:.36s}.five.rv.in figure:nth-child(5){animation-delay:.48s}
@keyframes muncul{from{opacity:0;transform:translateY(22px) scale(.92)}}
.pal i{transform-origin:left;transition:transform .9s cubic-bezier(.2,.75,.25,1)}
.panel.rv:not(.in) .pal i{transform:scaleX(0)}
.pal i:nth-child(2){transition-delay:.1s}.pal i:nth-child(3){transition-delay:.2s}.pal i:nth-child(4){transition-delay:.3s}.pal i:nth-child(5){transition-delay:.4s}

/* ======================= RINGKASAN HASIL (3 KARTU) ======================= */
.sc{transition:transform .3s ease,box-shadow .3s ease}
.sc.big{background:linear-gradient(135deg,#43101F,#7C2139,#5A1527);background-size:200% 200%;animation:aliran 9s ease infinite;position:relative;overflow:hidden}
.sc.big:before{content:"";position:absolute;right:-50px;top:-50px;width:180px;height:180px;border-radius:50%;
  background:radial-gradient(circle,rgba(242,193,78,.35),transparent 70%);animation:drift 8s ease-in-out infinite}
@keyframes aliran{0%,100%{background-position:0 50%}50%{background-position:100% 50%}}
.sc.big .vname{background:linear-gradient(100deg,#fff 30%,#FFE59A 50%,#fff 70%);background-size:220% 100%;
  -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;animation:kilau 6s linear infinite}
.sc.big .vname,.sc.big .lb,.sc.big .cap,.sc.big .conf{position:relative;z-index:1}
.conf i{transform-origin:left;transition:transform 1.2s cubic-bezier(.2,.75,.25,1) .3s;position:relative;overflow:hidden}
.conf i:after{content:"";position:absolute;inset:0;background:linear-gradient(100deg,transparent,rgba(255,255,255,.7),transparent);transform:translateX(-100%);animation:sapu 2.6s ease-in-out 1.5s infinite}
@keyframes sapu{to{transform:translateX(100%)}}
.sc.rv:not(.in) .conf i{transform:scaleX(0)}
.bestrow img{transition:transform .4s ease;box-shadow:0 8px 20px rgba(67,16,31,.18)}.sc:hover .bestrow img{transform:scale(1.08) rotate(-2deg)}
.bar i{transition:width .5s cubic-bezier(.2,.75,.25,1)}

/* ======================= KARTU HASIL (10 TOPENG) ======================= */
.mk{border-radius:18px;transition:transform .3s cubic-bezier(.2,.75,.25,1),box-shadow .3s ease,border-color .3s ease}
.mk-img{overflow:hidden;background:linear-gradient(160deg,#F7F1F1,#ECE3E4)}
.mk-img img{transition:transform .6s cubic-bezier(.2,.75,.25,1)}
.mk:hover .mk-img img{transform:scale(1.09)}
.mk-img:before{content:"";position:absolute;inset:0;z-index:1;pointer-events:none;
  background:linear-gradient(110deg,transparent 35%,rgba(255,255,255,.55) 50%,transparent 65%);transform:translateX(-120%);transition:transform .8s ease}
.mk:hover .mk-img:before{transform:translateX(120%)}
.mk-rank{z-index:2;box-shadow:0 4px 12px rgba(0,0,0,.28);font-size:.85rem;min-width:30px;height:30px}
.mk.in .mk-rank{animation:pop .6s cubic-bezier(.3,1.7,.5,1) .35s backwards}
@keyframes pop{from{transform:scale(0) rotate(-90deg)}}
.mk-name{font-size:1.02rem}
.mk-bar{height:6px;background:#EFE8E9}
.mk-bar i{transform-origin:left;transition:transform 1s cubic-bezier(.2,.75,.25,1) .35s;
  background:linear-gradient(90deg,#E0A526,#F6CC63);border-radius:4px}
.mk.rv:not(.in) .mk-bar i{transform:scaleX(0)}
.mk-score{font-weight:600}
.mk-score span:first-child{color:var(--ink);font-variant-numeric:tabular-nums}
.mk-score span:last-child{background:var(--soft);padding:.1rem .5rem;border-radius:999px}

/* peringkat 1: bingkai emas berdenyut + pita */
.mk.top{border-color:transparent;background:linear-gradient(#fff,#fff) padding-box,linear-gradient(135deg,#F2C14E,#FFF1BF,#E0A526,#F2C14E) border-box;
  border:2px solid transparent;box-shadow:0 10px 30px rgba(224,165,38,.35);animation:emas 3s ease-in-out infinite}
@keyframes emas{0%,100%{box-shadow:0 10px 30px rgba(224,165,38,.30)}50%{box-shadow:0 14px 40px rgba(224,165,38,.58)}}
.mk.top .mk-img:after{content:"TERMIRIP";position:absolute;right:8px;top:8px;z-index:2;background:linear-gradient(135deg,#F2C14E,#E0A526);color:#2A1A05;
  font-size:.62rem;font-weight:800;letter-spacing:.12em;padding:.28rem .6rem;border-radius:999px;box-shadow:0 4px 12px rgba(0,0,0,.25)}
.mk.top .mk-rank{animation:pop .6s cubic-bezier(.3,1.7,.5,1) .35s backwards,denyut 2s ease-in-out 1s infinite}

/* kartu yang dicentang "Mirip" ikut menyala */
div[data-testid="stColumn"]:has(input[type="checkbox"]:checked) .mk{border-color:#1FA29A;box-shadow:0 0 0 3px rgba(31,162,154,.28),0 12px 28px rgba(31,162,154,.18);transform:translateY(-3px)}
div[data-testid="stColumn"]:has(input[type="checkbox"]:checked) .mk-img:after{content:"✓ MIRIP";position:absolute;right:8px;top:8px;z-index:2;
  background:#1FA29A;color:#fff;font-size:.62rem;font-weight:800;letter-spacing:.1em;padding:.28rem .6rem;border-radius:999px;animation:pop .35s cubic-bezier(.3,1.7,.5,1)}
div[data-testid="stCheckbox"]{margin-top:.35rem}
div[data-testid="stCheckbox"] label{background:var(--soft);border:1px solid var(--line);border-radius:999px;padding:.3rem .8rem;width:100%;
  justify-content:center;cursor:pointer;transition:all .2s ease}
div[data-testid="stCheckbox"] label:hover{border-color:#1FA29A;background:#EAF7F6}
div[data-testid="stCheckbox"] label:has(input:checked){background:#1FA29A;border-color:#1FA29A}
div[data-testid="stCheckbox"] label:has(input:checked) p{color:#fff;font-weight:700}

/* ======================= TOMBOL ======================= */
.stButton>button,.stDownloadButton>button{transition:transform .2s ease,box-shadow .2s ease,background .2s,border-color .2s,color .2s}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-2px);box-shadow:0 8px 20px rgba(67,16,31,.16)}
.stButton>button:active,.stDownloadButton>button:active{transform:scale(.96)}
.st-key-body .stButton>button[kind="primary"],.st-key-body button[data-testid="stBaseButton-primary"]{animation:cahaya 2.6s ease-in-out infinite}
@keyframes cahaya{0%,100%{box-shadow:0 0 0 0 rgba(110,27,48,.40)}50%{box-shadow:0 0 0 9px rgba(110,27,48,0)}}

/* ======================= TAB, GRAFIK, TABEL ======================= */
.stTabs [data-baseweb="tab-panel"]{animation:up .5s cubic-bezier(.2,.75,.25,1) backwards}
[data-testid="stPlotlyChart"]{animation:up .7s cubic-bezier(.2,.75,.25,1) backwards}
[data-testid="stExpander"]{transition:box-shadow .25s ease,border-color .25s ease}[data-testid="stExpander"]:hover{border-color:var(--m);box-shadow:0 8px 22px rgba(67,16,31,.08)}
table.t tr{transition:background .2s}table.t tr:hover td{background:#FBF4F5}
[data-testid="stSpinner"] svg,[data-testid="stSpinner"] i{color:var(--m)}

/* ======================= ANGKA KPI ======================= */
.kpi b,.facts b,.mk-score span:first-child{font-variant-numeric:tabular-nums}

@media (max-width:820px){.mk.top .mk-img:after{font-size:.55rem;padding:.2rem .45rem}}
@media (prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;transition:none!important}
  .mk.rv:not(.in) .mk-bar i,.sc.rv:not(.in) .conf i,.panel.rv:not(.in) .pal i{transform:none!important}}
/* ======================= PERBAIKAN: footer bocor (celah putih di bawah) ======================= */
[data-testid="stLayoutWrapper"]:has(>.st-key-fx),.st-key-fx{position:absolute!important;left:0;bottom:0;width:0!important;height:0!important;margin:0!important;padding:0!important;overflow:hidden!important;border:0!important}
.st-key-fx *{margin:0!important;padding:0!important}
[data-testid="stMain"],[data-testid="stMainBlockContainer"],.main,section.main{padding-bottom:0!important;margin-bottom:0!important}
[data-testid="stMainBlockContainer"]{min-height:0!important}
[data-testid="stBottom"],[data-testid="stBottomBlockContainer"]{display:none!important}
.st-key-footer{margin:0!important}
[data-testid="stLayoutWrapper"]:has(>.st-key-footer),[data-testid="stElementContainer"]:has(.poleng){margin:0!important;padding:0!important}
</style>
"""
st.markdown(EXTRA_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ model dan pembantu
@st.cache_resource(show_spinner="Memuat model ...")
def load_model(model_dir):
    return CBIRModel.load(model_dir)


def find_model_dir():
    env = os.environ.get("CBIR_MODEL_DIR")
    for p in ([Path(env)] if env else []) + [BASE / "notebook" / "model_cbir", BASE / "model_cbir"]:
        if (p / "meta.json").exists():
            return p
    return None


model_dir = find_model_dir()
if model_dir is None:
    st.error("Folder model tidak ditemukan. Jalankan notebook sampai sel 15b, lalu pastikan folder `model_cbir` ada di "
             "`notebook/` atau di samping file ini (atau isi variabel lingkungan CBIR_MODEL_DIR).")
    st.stop()
model = load_model(str(model_dir))
MINW = float(getattr(model, "min_weight", 0.0))


def load_performance(mdir):
    f = Path(mdir) / "performance.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def get_perf():
    return getattr(model, "performance", None) or load_performance(str(model_dir))


def blocks_to_weights(w_hsv, w_hog, w_hu, w_lbp):
    v = [max(float(x), MINW) for x in (w_hsv, w_hog, w_hu, w_lbp)]
    tot = sum(v)
    return model.default_weights() if tot <= 0 else {b: x / tot for b, x in zip(BLOCKS, v)}


def idr(n):
    return f"{n:,}".replace(",", ".")


def short(label):
    return label.replace("Topeng ", "")


def uri_from_bgr(img, side=480, q=88):
    h, w = img.shape[:2]
    s = side / max(h, w)
    if s != 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + b64encode(buf.tobytes()).decode()


@lru_cache(maxsize=1024)
def thumb_uri(path):
    return "data:image/jpeg;base64," + b64encode(Path(path).read_bytes()).decode()


def thumb_of(i):
    t = model.gallery.iloc[i]["thumb"]
    p = model.thumbs_dir / t if isinstance(t, str) and t else None
    return thumb_uri(str(p)) if p is not None and p.exists() else ""


def zscore(s):
    return (s - s.mean()) / max(float(s.std()), 1e-8)


def style(fig, h=340):
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=28, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Schibsted Grotesk, sans-serif", color=INK, size=13),
                      legend=dict(orientation="h", y=-0.2, bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(bgcolor="#FFFFFF", font_color=INK))
    fig.update_xaxes(gridcolor="#E3E7DD", zerolinecolor="#B9C0B3")
    fig.update_yaxes(gridcolor="#E3E7DD", zerolinecolor="#B9C0B3")
    return fig


def show(fig, h=340):
    st.plotly_chart(style(fig, h), config={"displayModeBar": False}, **FULL_PLOT)


def section(title, text=None):
    st.markdown(f'<div class="sect">{title}</div>' + (f'<div class="sub">{text}</div>' if text else ""), unsafe_allow_html=True)


def how(text):
    st.markdown(f'<div class="how">{text}</div>', unsafe_allow_html=True)


def goto(page):
    st.session_state["nav"] = page
    st.session_state["_nav_count"] = st.session_state.get("_nav_count", 0) + 1


def keyed_container(key, **kw):
    try:
        return st.container(key=key, **kw)
    except TypeError:
        return st.container(**kw)


# ------------------------------------------------------------------ status yang dijaga antarhalaman
# Widget yang tidak tampil pada satu putaran akan dilupakan Streamlit; menugaskan ulang nilainya menjaga status saat pindah halaman.
tags = list(model.meta["scenarios"])
st.session_state.setdefault("scen_sel", model.meta["default_scenario"])
if st.session_state.get("nav") not in PAGES:
    st.session_state["nav"] = "Beranda"
for _k in [k for k in list(st.session_state) if k in ("wc", "wh", "wu", "wt", "scen_sel", "w_scen", "up_n") or k.startswith("rel_")]:
    st.session_state[_k] = st.session_state[_k]
scen = st.session_state["scen_sel"] if st.session_state["scen_sel"] in tags else model.meta["default_scenario"]
model.use_scenario(scen)
_w0 = model.default_weights("w2")
DEFAULTS = {"wc": round(_w0["hsv"], 2), "wh": round(_w0["hog"], 2), "wu": round(_w0["hu"], 2), "wt": round(_w0["lbp"], 2)}
if st.session_state.get("w_scen") != scen:
    st.session_state.update(DEFAULTS, w_scen=scen)

# ------------------------------------------------------------------ pembacaan foto kueri
def explain_query(bgr):
    """Visual 'apa yang dilihat sistem': area topeng, siluet, garis HOG, pola LBP, dan palet warna."""
    res, cmask, smask = preprocess(bgr)
    keep = (smask[..., None] > 0)
    dim = np.where(keep, res, (res * 0.25).astype(np.uint8)).astype(np.uint8)
    gray = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY)
    fg = gray.copy()
    fg[smask == 0] = 255
    _, hv = hog(fg, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys", visualize=True)
    hv = exposure.rescale_intensity(hv, in_range=(0, float(np.percentile(hv, 99.5)) + 1e-6), out_range=(0, 1))
    hog_img = (hv[..., None] * np.array([73, 165, 210])).astype(np.uint8)
    lbp = local_binary_pattern(fg, 8, 1, "nri_uniform")
    lbp_img = cv2.cvtColor((lbp / max(float(lbp.max()), 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    pix = res[cmask > 0].reshape(-1, 3).astype(np.float32)
    if len(pix) < 50:
        pix = res.reshape(-1, 3).astype(np.float32)
    pix = pix[:: max(1, len(pix) // 2500)]
    k = int(min(5, len(pix)))
    cv2.setRNGSeed(42)
    _, lab, cen = cv2.kmeans(pix, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 3, cv2.KMEANS_PP_CENTERS)
    cnt = np.bincount(lab.ravel(), minlength=k)
    palette = [("#%02x%02x%02x" % tuple(int(v) for v in cen[i][::-1]), float(cnt[i] / cnt.sum())) for i in np.argsort(-cnt)]
    return dict(crop=uri_from_bgr(dim, 256), sil=uri_from_bgr(cv2.cvtColor(smask, cv2.COLOR_GRAY2BGR), 256),
                hog=uri_from_bgr(hog_img, 256), lbp=uri_from_bgr(lbp_img, 256), palette=palette, crop_bgr=dim)


def start_search(raw, scen):
    bgr = decode_image(raw)
    st.session_state.update(sess=model.start(bgr), scen=scen, q_uri=uri_from_bgr(bgr), expl=explain_query(bgr), hist=[])


def send_feedback():
    s = st.session_state["sess"]
    pos = [i for i in s.shown if st.session_state.get(f"rel_{s.round}_{i}")]
    st.session_state["hist"].append({"Putaran": s.round, "Mirip": len(pos), "Tidak mirip": len(s.shown) - len(pos)})
    model.feedback(s, pos)


def reset_search():
    for k in ("sess", "scen", "q_uri", "expl", "hist", "seen", "raw"):
        st.session_state.pop(k, None)


def new_photo():
    reset_search()
    st.session_state["up_n"] = st.session_state.get("up_n", 0) + 1


@st.cache_data(show_spinner="Menyusun peta kemiripan ...")
def pca_map(_m, scen):
    """Proyeksi 2D semua fitur galeri (PCA acak) agar kedekatan antar topeng bisa dilihat."""
    X = np.hstack([_m.gn[b] for b in BLOCKS]).astype(np.float32)
    mu = X.mean(axis=0)
    Xc = X - mu
    rng = np.random.default_rng(42)
    Y = Xc @ rng.standard_normal((Xc.shape[1], 8)).astype(np.float32)
    for _ in range(3):
        Y = Xc @ (Xc.T @ Y)
    Q, _ = np.linalg.qr(Y)
    _, S, Vt = np.linalg.svd(Q.T @ Xc, full_matrices=False)
    comps = Vt[:2]
    var = float((S[:2] ** 2).sum() / (Xc ** 2).sum())
    return Xc @ comps.T, comps, mu, var


@st.cache_data(show_spinner=False)
def lens_uris(_m, key):
    valid = [i for i, t in enumerate(_m.gallery["thumb"]) if isinstance(t, str) and t]
    return [thumb_of(i) for i in random.Random(5).sample(valid, min(3, len(valid)))]


@st.cache_data(show_spinner=False)
def class_cards(_m, key):
    labs = _m.gallery["label"].to_numpy()
    thumbs = _m.gallery["thumb"].tolist()
    out = []
    for lab in sorted(set(labs)):
        idx = [i for i in np.flatnonzero(labs == lab) if isinstance(thumbs[i], str) and thumbs[i]]
        out.append((lab, int((labs == lab).sum()), thumb_of(int(idx[len(idx) // 2])) if idx else ""))
    return out


# ------------------------------------------------------------------ kerangka: header, band judul, footer
BRAND = ('<div class="brand"><svg viewBox="0 0 40 40"><path d="M20 3c-7 0-12 5-12 12 0 10 5 18 12 22 7-4 12-12 12-22 0-7-5-12-12-12z" fill="#fff"/>'
         '<path d="M13 15c2-2.4 5-2.4 6.5 0M20.5 15c1.5-2.4 4.5-2.4 6.5 0M15 26c3 2 7 2 10 0" stroke="#6E1B30" stroke-width="2.2" fill="none" stroke-linecap="round"/>'
         '<path d="M13 5l3.5 3 3.5-5 3.5 5 3.5-3" stroke="#F2C14E" stroke-width="2" fill="none" stroke-linejoin="round" stroke-linecap="round"/></svg>'
         '<div><b>tapel</b><small>PINDAI TOPENG BALI</small></div></div>')
PAGEHEAD = {"Pencarian": ("PENCARIAN", "Temukan topeng yang mirip", "Unggah satu foto. Sistem membaca warna, garis, siluet, dan tekstur, lalu menampilkan sepuluh topeng terdekat."),
            "Jenis": ("KOLEKSI", "Jenis topeng Bali", "Jelajahi isi koleksi dan kenali karakter tiap jenis topeng."),
            "Cara Kerja": ("CARA KERJA", "Dari foto sampai hasil", "Tahapan, fitur, dan rumus yang dipakai, dijelaskan apa adanya."),
            "Riset": ("RISET", "Hasil evaluasi model", "Angka pengujian apa adanya, termasuk keterbatasannya."),
            "Kontak": ("KONTAK", "Punya pertanyaan atau saran?", "Kirim pesan kepada kami atau kenali tim di balik Tapel.")}


def render_topbar():
    menu = [p for p in PAGES if p != "Pencarian"]
    with keyed_container("topbar"):
        cols = st.columns([2.6, 1, .85, 1.25, .85, .95, 1.6], gap="small")
        cols[0].markdown(BRAND, unsafe_allow_html=True)
        for col, pg in zip(cols[1:6], menu):
            col.button(pg, key=f"nav_{pg}", type="primary" if st.session_state["nav"] == pg else "secondary",
                       on_click=goto, args=(pg,), **FULL_BTN)
        cols[6].button("Cari Topeng", key="nav_cta", on_click=goto, args=("Pencarian",), **FULL_BTN)


def pagehead(page):
    ey, t, sub = PAGEHEAD[page]
    with keyed_container("pagehead"):
        st.markdown(f'<div class="ph"><span class="ey">{ey}</span><div class="tt">{t}</div><div class="ss">{sub}</div></div>', unsafe_allow_html=True)


def footer():
    st.markdown('<div class="poleng"></div>', unsafe_allow_html=True)
    with keyed_container("footer"):
        st.markdown('<div class="foot"><div class="col"><b>Tapel</b>Pencarian topeng Bali berbasis isi citra. Model dilatih pada data latih, bobot fitur '
                    'dipilih lewat data validasi, dan kinerjanya diukur pada data uji.</div>'
                    f'<div class="col">{idr(model.meta["n_gallery"])} citra koleksi<br>{len(model.meta["classes"])} jenis topeng<br>'
                    f'{len(BLOCKS)} fitur visual: warna, garis, siluet, tekstur</div>'
                    '<div class="copy">Hasil pencarian adalah perkiraan berdasarkan kemiripan visual. Keterangan karakter topeng sebaiknya dicek ke rujukan budaya.</div></div>',
                    unsafe_allow_html=True)


def center_head(eyebrow, title, text):
    st.markdown(f'<div class="ch"><span class="ey">{eyebrow}</span><div class="t">{title}</div><div class="s">{text}</div></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ halaman: beranda
MASK_SVG = ('<svg viewBox="0 0 300 340" xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="gg" x1="0" y1="0" x2="0" y2="1">'
            '<stop offset="0" stop-color="#FFD86B"/><stop offset="1" stop-color="#C98A1E"/></linearGradient></defs>'
            '<path d="M62 118L74 52 108 88 150 22 192 88 226 52 238 118Z" fill="url(#gg)" stroke="#43101F" stroke-width="5" stroke-linejoin="round"/>'
            '<circle cx="150" cy="70" r="9" fill="#B4222F" stroke="#43101F" stroke-width="3"/>'
            '<path d="M58 122C58 104 242 104 242 122 252 222 206 306 150 326 94 306 48 222 58 122Z" fill="#F6EAD0" stroke="#43101F" stroke-width="5"/>'
            '<path d="M82 152Q114 126 142 152M158 152Q186 126 218 152" stroke="#43101F" stroke-width="10" fill="none" stroke-linecap="round"/>'
            '<ellipse cx="112" cy="176" rx="21" ry="12" fill="#fff" stroke="#43101F" stroke-width="4"/><circle cx="112" cy="176" r="6.5" fill="#43101F"/>'
            '<ellipse cx="188" cy="176" rx="21" ry="12" fill="#fff" stroke="#43101F" stroke-width="4"/><circle cx="188" cy="176" r="6.5" fill="#43101F"/>'
            '<path d="M150 176L137 230Q150 240 163 230Z" fill="#E8D3A6" stroke="#43101F" stroke-width="4" stroke-linejoin="round"/>'
            '<path d="M102 264Q150 290 198 264Q150 250 102 264Z" fill="#8E1F2E" stroke="#43101F" stroke-width="4" stroke-linejoin="round"/>'
            '<path d="M120 262l7 17 7-15M166 264l7 15 7-17" fill="#fff" stroke="#43101F" stroke-width="3" stroke-linejoin="round"/>'
            '<circle cx="86" cy="214" r="8" fill="#E0A526" opacity=".85"/><circle cx="214" cy="214" r="8" fill="#E0A526" opacity=".85"/></svg>')
ICONS = {
    "eye": '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    "loop": '<path d="M21 12a9 9 0 1 1-3-6.7"/><path d="M21 3v6h-6"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/>',
    "map": '<circle cx="6" cy="7" r="2"/><circle cx="17" cy="6" r="2"/><circle cx="12" cy="16" r="2"/><circle cx="19" cy="17" r="2"/>',
    "sliders": '<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>',
    "download": '<path d="M12 3v12m0 0l-4-4m4 4l4-4M4 21h16"/>',
    "mail": '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 7l9 6 9-6"/>',
    "phone": '<path d="M5 4h4l2 5-2.5 1.5a11 11 0 0 0 5 5L15 13l5 2v4a2 2 0 0 1-2 2A16 16 0 0 1 3 6a2 2 0 0 1 2-2z"/>',
    "pin": '<path d="M12 21s-7-6.2-7-11a7 7 0 0 1 14 0c0 4.8-7 11-7 11z"/><circle cx="12" cy="10" r="2.5"/>',
}
FEATURES = [("eye", "Membaca empat fitur visual", "Warna, garis, siluet, dan tekstur dihitung dari area topeng saja, bukan dari latar."),
            ("loop", "Umpan balik Rocchio", "Tandai hasil yang mirip, lalu pencarian disempurnakan pada putaran berikutnya."),
            ("search", "Penjelasan tiap hasil", "Setiap kartu menunjukkan fitur yang paling menyumbang pada skornya."),
            ("map", "Peta kedekatan", "Lihat posisi foto Anda di antara ribuan citra koleksi dalam satu peta."),
            ("sliders", "Bobot fitur bisa diatur", "Geser seberapa penting warna, garis, siluet, dan tekstur sesuai kebutuhan."),
            ("download", "Hasil bisa diunduh", "Simpan sepuluh hasil teratas beserta skornya sebagai berkas CSV.")]
FEATS = [
    ("Warna", "HSV", "Sebaran warna dan kecerahan pada area topeng: merah, emas, putih, hijau.", GOLD, "#FBF1D9",
     '<div class="vis pal5"><i style="background:#B4222F"></i><i style="background:#E0A526"></i><i style="background:#F6EAD0"></i>'
     '<i style="background:#1FA29A"></i><i style="background:#43101F"></i></div>'),
    ("Garis dan kontur", "HOG", "Arah tepi pada alis, hidung, mulut, dan hiasan kepala.", BLUE, "#E4EEFB",
     '<div class="vis"><svg viewBox="0 0 120 64" height="64"><g stroke="#3B7DD8" stroke-width="3.2" stroke-linecap="round">'
     '<path d="M14 50L30 20M36 52L52 16M58 48L68 22M78 52L98 24M94 50L110 30"/></g></svg></div>'),
    ("Siluet", "Hu Moments", "Bentuk luar topeng, tidak terpengaruh posisi dan ukuran foto.", LAV, "#EEE7FA",
     '<div class="vis"><svg viewBox="0 0 120 64" height="64"><path d="M60 6c18 0 30 12 30 30 0 12-8 22-18 22H48C38 58 30 48 30 36 30 18 42 6 60 6z" fill="#8A5CD0"/></svg></div>'),
    ("Tekstur", "LBP", "Pola permukaan halus seperti ukiran dan ornamen.", TEAL, "#DDF3F1", '<div class="vis dots"></div>'),
]
FLOW = [("Segmentasi", "GrabCut memisahkan topeng dari latar. Area topeng dipotong, diubah ke 128×128, dan kecerahannya diratakan dengan CLAHE."),
        ("Ekstraksi fitur", "Empat vektor dihitung: warna HSV, arah garis HOG, siluet Hu Moments, dan pola permukaan LBP."),
        ("Normalisasi", "Tiap vektor dinormalisasi dengan statistik koleksi supaya skalanya sebanding."),
        ("Fusi berbobot", "Kemiripan cosine tiap fitur dibakukan lalu dijumlahkan menurut bobot. Hasilnya diurutkan."),
        ("Umpan balik", "Topeng yang ditandai mirip menggeser kueri mendekat, yang tidak mirip menjauh (Rocchio).")]

FAQ = [("Foto seperti apa yang memberi hasil terbaik?", "Satu topeng di tengah gambar, latar polos, cahaya cukup, dan wajah topeng menghadap depan. Hindari foto yang memotong sebagian topeng."),
       ("Format dan ukuran apa yang didukung?", "JPG, JPEG, PNG, BMP, dan WebP. Foto besar diperkecil otomatis oleh sistem. Batas ukuran berkas mengikuti pengaturan Streamlit (bawaan 200 MB)."),
       ("Apa arti skor pada kartu hasil?", "Skor bukan persentase. Skor adalah jumlah berbobot kemiripan cosine yang sudah dibakukan per pencarian, jadi hanya bermakna untuk membandingkan hasil pada pencarian yang sama."),
       ("Kenapa hasilnya tidak sesuai harapan?", "Penyebab tersering adalah latar ramai yang membuat pemisahan topeng meleset. Coba foto lain, ubah bobot fitur di panel pengaturan, atau pakai umpan balik."),
       ("Bagaimana cara kerja umpan balik?", "Centang topeng yang menurut Anda mirip, lalu tekan Sempurnakan hasil. Sistem menggeser pencarian mendekat ke yang mirip dan menjauh dari yang tidak, lalu menampilkan citra baru."),
       ("Apa beda pilihan cara galeri diproses?", "Foto unggahan selalu dipotong otomatis, jadi pilihan pertama (potong otomatis) paling sesuai dengan kondisi itu. Pilihan kedua memakai potongan dari anotasi."),
       ("Apakah foto saya disimpan?", "Foto hanya disimpan di memori sesi selama Anda memakai aplikasi dan tidak ditulis ke berkas oleh aplikasi ini. Tombol Cari foto lain menghapusnya dari sesi."),
       ("Bisakah perkiraan jenis topeng dipercaya sepenuhnya?", "Tidak sepenuhnya. Perkiraan dihitung dari jenis yang muncul di sepuluh hasil teratas. Lihat halaman Riset untuk ketepatan sebenarnya per jenis.")]


def page_home():
    P = get_perf()
    try:
        uris = lens_uris(model, str(model_dir))
    except Exception:
        uris = []
    lens = f'<div class="lens" style="background-image:url(\'{uris[0]}\')"></div>' if uris else ""
    with keyed_container("hero"):
        a, b = st.columns([1.05, 1], gap="large")
        with a:
            st.markdown('<span class="ey">PENCARIAN TOPENG BERBASIS ISI CITRA</span>'
                        '<div class="hero-h">Satu foto topeng,<span>sepuluh yang paling mirip.</span></div>'
                        '<p class="hero-p">Tapel membaca warna, garis, siluet, dan tekstur topeng dari foto Anda, lalu mencari citra '
                        'yang paling dekat di seluruh koleksi. Tandai yang memang mirip, dan hasilnya disempurnakan.</p>', unsafe_allow_html=True)
            b1, b2, _ = st.columns([1.15, 1.25, .5], gap="small")
            b1.button("Cari Topeng", type="primary", key="hero_go1", on_click=goto, args=("Pencarian",), **FULL_BTN)
            b2.button("Lihat Cara Kerja", key="hero_go2", on_click=goto, args=("Cara Kerja",), **FULL_BTN)
            st.markdown(f'<div class="facts"><div><b>{idr(model.meta["n_gallery"])}</b><span>citra koleksi</span></div>'
                        f'<div><b>{len(model.meta["classes"])}</b><span>jenis topeng</span></div>'
                        f'<div><b>{len(BLOCKS)}</b><span>fitur visual</span></div></div>', unsafe_allow_html=True)
        with b:
            st.markdown(f'<div class="vis-wrap"><div class="vis-circle"></div><div class="vis-mask">{MASK_SVG}</div>{lens}'
                        f'<div class="chip" style="left:0;top:12%"><i style="background:{GOLD}"></i>Warna</div>'
                        f'<div class="chip" style="right:2%;top:8%"><i style="background:{LAV}"></i>Siluet</div>'
                        f'<div class="chip" style="left:2%;bottom:20%"><i style="background:{BLUE}"></i>Garis</div>'
                        f'<div class="chip" style="left:38%;bottom:0"><i style="background:{TEAL}"></i>Tekstur</div></div>', unsafe_allow_html=True)

    with keyed_container("sec_w1"):
        center_head("FITUR", "Dari satu foto sampai penjelasan hasil", "Semua yang dibutuhkan untuk mengenali topeng Bali, tanpa keahlian teknis.")
        st.markdown('<div class="icards">' + "".join(
            f'<div class="icard"><div class="icon" style="--c:{CARD_COLORS[i][0]};--tint:{CARD_COLORS[i][1]}"><svg viewBox="0 0 24 24">{ICONS[ic]}</svg></div>'
            f'<b>{t}</b><p>{d}</p></div>' for i, (ic, t, d) in enumerate(FEATURES)) + "</div>", unsafe_allow_html=True)

    with keyed_container("sec_s1"):
        center_head("FITUR VISUAL", "Empat cara sistem melihat topeng", "Masing-masing dihitung terpisah, lalu digabung menurut bobot.")
        st.markdown('<div class="fcards">' + "".join(
            f'<div class="fc" style="--c:{c};--tint:{tint}">{vis}<b>{t}</b><small>{m}</small><p>{d}</p></div>' for t, m, d, c, tint, vis in FEATS) + "</div>",
            unsafe_allow_html=True)

    with keyed_container("sec_w2"):
        center_head("KOLEKSI", "Jenis topeng yang dikenali", "Dari tokoh tua yang bijak sampai Barong pelindung desa.")
        try:
            cc = class_cards(model, str(model_dir))
        except Exception:
            cc = []
        st.markdown('<div class="ccards">' + "".join(
            f'<div class="cc" style="--c:{CARD_COLORS[i % 6][0]};--tint:{CARD_COLORS[i % 6][1]}"><div class="im"><img src="{uri}"></div>'
            f'<b>{short(lab)}</b><span>{idr(n)} citra. {DESC.get(lab, "").split(". ")[0]}</span></div>' for i, (lab, n, uri) in enumerate(cc)) + "</div>",
            unsafe_allow_html=True)

    with keyed_container("sec_s2"):
        center_head("RISET", "Seberapa baik modelnya?", "Angka dari evaluasi notebook pada data uji, ditampilkan apa adanya.")
        cards = [(idr(model.meta["n_gallery"]), "citra dalam koleksi", f"Dari {len(model.meta['classes'])} jenis topeng Bali.")]
        if P:
            sx = P["scenarios"].get("s2b_praproses_otomatis") or P["scenarios"].get("s2_praproses_penuh") or {}
            if sx.get("model2"):
                cards.append((f"{sx['model2']['P@10']:.1f}%".replace(".", ","), "ketepatan di 10 hasil teratas",
                              f"Data uji, potong otomatis. Baseline: {sx['baseline']['P@10']:.1f}%".replace(".", ",") + "."))
                cards.append((f"{sx['model2']['mAP']:.1f}%".replace(".", ","), "mAP ketat", f"Baseline: {sx['baseline']['mAP']:.1f}%".replace(".", ",") + "."))
            fd = P.get("feedback_diff")
            if fd:
                cards.append((f"{fd['diff']:+.1f}".replace(".", ","), "poin mAP dari umpan balik", f"Setelah {P['feedback_rounds']} putaran, dibanding kontrol."))
        st.markdown('<div class="kpis">' + "".join(f'<div class="kpi" style="--c:{CARD_COLORS[i][0]}"><b>{x}</b><span>{y}</span><small>{z}</small></div>'
                                                   for i, (x, y, z) in enumerate(cards[:4])) + "</div>", unsafe_allow_html=True)
        r1, _ = st.columns([1, 3])
        r1.button("Lihat riset lengkap", key="home_riset", on_click=goto, args=("Riset",), **FULL_BTN)

    with keyed_container("sec_w3"):
        center_head("FAQ", "Pertanyaan yang sering muncul", "Tips foto, arti skor, dan jawaban singkat untuk hal yang sering membingungkan.")
        _l, mid, _r = st.columns([1, 6, 1])
        with mid:
            for q, a in FAQ:
                with st.expander(q):
                    st.markdown(a)

    with keyed_container("cta"):
        c1, c2 = st.columns([3, 1], gap="large")
        c1.markdown('<div class="cta-h">Punya foto topeng yang ingin dikenali?</div>'
                    '<p class="cta-p">Unggah satu foto, dan dalam beberapa detik Anda mendapat sepuluh topeng paling mirip beserta alasannya.</p>', unsafe_allow_html=True)
        c2.write("")
        c2.button("Unggah Foto Sekarang", key="cta_go", on_click=goto, args=("Pencarian",), **FULL_BTN)


# ------------------------------------------------------------------ halaman: cari
def tile(name, uri, rank=None, score=None, top=False, bar=None, note=None):
    badge = f'<span class="mk-rank">{rank}</span>' if rank else ""
    foot = ""
    if score is not None:
        foot = f'<div class="mk-bar"><i style="width:{bar:.0f}%"></i></div><div class="mk-score"><span>skor {score:.2f}</span><span>{note or ""}</span></div>'
    return (f'<div class="mk{" top" if top else ""}"><div class="mk-img"><img src="{uri}">{badge}</div>'
            f'<div class="mk-body"><div class="mk-name">{name}</div>{foot}</div></div>')


def stepper(active):
    names = ["Unggah foto", "Sistem membaca", "Lihat hasil", "Sempurnakan"]
    st.markdown('<div class="stepper">' + "".join(f'<div class="sp{" on" if i <= active else ""}"><b>{i + 1}</b>{n}</div>'
                                                  for i, n in enumerate(names)) + "</div>", unsafe_allow_html=True)


def page_search():
    st.markdown('<div class="sub">Gunakan foto satu topeng dengan latar yang tidak terlalu ramai. Format JPG, PNG, BMP, atau WebP.</div>', unsafe_allow_html=True)
    has = "raw" in st.session_state
    stepper(0 if not has else (3 if st.session_state.get("hist") else 2))

    with st.expander("Pengaturan pencarian: bobot fitur dan cara galeri diproses"):
        st.markdown("**Seberapa penting tiap fitur?**")
        sc = st.columns(4, gap="medium")
        wc = sc[0].slider("Warna", MINW, 1.0, step=0.05, key="wc", help="Sebaran warna pada area topeng.")
        wh = sc[1].slider("Garis dan kontur (HOG)", MINW, 1.0, step=0.05, key="wh", help="Arah tepi: alis, hidung, mulut, hiasan.")
        wu = sc[2].slider("Siluet (Hu Moments)", MINW, 1.0, step=0.05, key="wu", help="Bentuk luar topeng.")
        wt = sc[3].slider("Tekstur (LBP)", MINW, 1.0, step=0.05, key="wt", help="Pola permukaan halus seperti ukiran.")
        tot = (wc + wh + wu + wt) or 1.0
        pc, ph, pu, pt = (round(100 * x / tot) for x in (wc, wh, wu, wt))
        st.markdown(f'<div class="bar"><i style="width:{pc}%;background:{GOLD}"></i><i style="width:{ph}%;background:{BLUE}"></i>'
                    f'<i style="width:{pu}%;background:{LAV}"></i><i style="width:{pt}%;background:{TEAL}"></i></div>'
                    f'<div class="legend"><span>Warna {pc}%</span><span>HOG {ph}%</span><span>Hu {pu}%</span><span>LBP {pt}%</span></div>',
                    unsafe_allow_html=True)
        e1, e2 = st.columns([1, 2], gap="medium")
        e1.button("Kembalikan ke bobot validasi", key="reset_w", on_click=lambda: st.session_state.update(DEFAULTS), **FULL_BTN)
        e2.selectbox("Cara galeri diproses", tags, key="scen_sel", format_func=lambda t: SCEN_NAMES.get(t, t),
                     help="Foto unggahan pengguna selalu dipotong otomatis. Pilihan pertama paling sesuai dengan kondisi itu.")
        st.caption("Bobot awal dipilih otomatis lewat data validasi di notebook." +
                   (f" Setiap fitur wajib berbobot minimal {100 * MINW:.0f}%, sehingga tekstur (LBP) selalu ikut dihitung." if MINW > 0 else ""))

    if not has:
        up = st.file_uploader("Unggah foto topeng", type=["jpg", "jpeg", "png", "bmp", "webp"], label_visibility="collapsed",
                              key=f"up_{st.session_state.get('up_n', 0)}")
        if up is None:
            st.markdown('<div class="tips"><div class="tip"><b>Satu topeng saja</b><span>Foto dengan satu topeng di tengah memberi hasil paling tepat.</span></div>'
                        '<div class="tip"><b>Latar polos</b><span>Latar ramai bisa membuat pemisahan topeng meleset.</span></div>'
                        '<div class="tip"><b>Cahaya cukup</b><span>Hindari bayangan keras atau foto yang terlalu gelap.</span></div></div>', unsafe_allow_html=True)
            return
        st.session_state["raw"] = up.getvalue()
        st.rerun()

    raw = st.session_state["raw"]
    key = hashlib.md5(raw).hexdigest() + scen
    if st.session_state.get("seen") != key:
        with st.spinner("Membaca foto dan menghitung fitur ..."):
            try:
                start_search(raw, scen)
            except ValueError as e:
                st.error(f"{e} Unggah foto lain.")
                reset_search()
                return
        st.session_state["seen"] = key

    sess, ex = st.session_state["sess"], st.session_state["expl"]
    weights = blocks_to_weights(wc, wh, wu, wt)
    results = model.rank(sess, weights, TOP_K)
    zs = {b: zscore(model.gn[b] @ sess.qb[b]) if model.info["zscore"] else model.gn[b] @ sess.qb[b] for b in BLOCKS}
    contrib = {i["id"]: {g: sum(weights.get(b, 0) * float(zs[b][i["id"]]) for b in bl) for g, bl in GROUPS.items()} for i in results}
    cnt = Counter(r["label"] for r in results).most_common()
    name, k = cnt[0]
    top = results[0]
    verdict = "Mayoritas jelas, perkiraan ini cukup kuat." if k >= 6 else ("Cukup condong, tetapi ada jenis lain yang berdekatan." if k >= 4
                                                                       else "Hasil bercampur, perkiraan ini kurang pasti.")
    top_uri = thumb_uri(top["thumb"]) if top["thumb"] and Path(top["thumb"]).exists() else ""
    bar_w = (f'<div class="bar"><i style="width:{round(100 * weights["hsv"])}%;background:{GOLD}"></i><i style="width:{round(100 * weights["hog"])}%;background:{BLUE}"></i>'
             f'<i style="width:{round(100 * weights["hu"])}%;background:{LAV}"></i><i style="width:{round(100 * weights["lbp"])}%;background:{TEAL}"></i></div>')

    top_l, top_r = st.columns([5, 1.3], gap="small")
    top_l.markdown(f'<div class="sub" style="margin:0;padding-top:.5rem">Putaran umpan balik <b style="color:var(--ink)">{sess.round}</b>. '
                   'Foto Anda sudah dibaca; hasil di bawah mengikuti bobot fitur yang aktif.</div>', unsafe_allow_html=True)
    top_r.button("Cari foto lain", key="new_top", on_click=new_photo, **FULL_BTN)

    section("Cara sistem membaca foto Anda", "Sebelum mencari, foto dipisahkan dari latarnya lalu diubah menjadi empat jenis angka: warna, garis, siluet, dan tekstur.")
    items = [(st.session_state["q_uri"], "Foto Anda", "Gambar asli yang diunggah."),
             (ex["crop"], "Area topeng", "Hasil segmentasi dan pemotongan. Latar digelapkan."),
             (ex["sil"], "Siluet", "Dipakai untuk Hu Moments, yaitu ukuran bentuk luar."),
             (ex["hog"], "Arah garis (HOG)", "Setiap sel menunjukkan arah tepi dominan. Garis terang berarti tepi kuat."),
             (ex["lbp"], "Pola permukaan (LBP)", "Setiap piksel diberi kode pola lokal. Ukiran halus tampak sebagai pola berulang.")]
    st.markdown('<div class="five">' + "".join(f'<figure><img class="pic" src="{u}"><figcaption><b>{t}</b>{d}</figcaption></figure>'
                                                for u, t, d in items) + "</div>", unsafe_allow_html=True)
    pal = "".join(f'<i style="width:{100 * p:.1f}%;background:{c}" title="{c}"></i>' for c, p in ex["palette"])
    st.markdown(f'<div class="panel" style="margin-top:1rem;height:auto"><h4>Warna dominan</h4><div class="pal">{pal}</div>'
                '<div class="cap">Lima kelompok warna terbesar pada area topeng. Lebar tiap blok sesuai luas warnanya. '
                'Fitur warna sebenarnya berupa histogram HSV 16×4×4, bukan lima warna ini; palet ini hanya ringkasan visualnya.</div></div>',
                unsafe_allow_html=True)
    how("<b>Alurnya.</b> Foto Anda dipotong ke area topeng, empat fitur dihitung dari area itu, lalu dibandingkan dengan fitur setiap citra koleksi. "
        "Skor tiap fitur digabung menurut bobot, dan sepuluh skor tertinggi ditampilkan di bawah.")

    st.markdown(
        f'<div class="sumrow"><div class="sc big"><div class="lb">Perkiraan jenis topeng</div><div class="vname">{short(name)}</div>'
        f'<div class="conf"><i style="width:{100 * k / len(results):.0f}%"></i></div>'
        f'<div class="cap"><b>{k} dari {len(results)}</b> hasil teratas bertipe ini. {verdict}</div></div>'
        f'<div class="sc"><div class="lb">Pencocokan terbaik</div><div class="bestrow"><img src="{top_uri}"><div>'
        f'<div class="disp" style="font-size:1.25rem;line-height:1.2">{short(top["label"])}</div><div class="cap">skor {top["score"]:.2f}</div></div></div></div>'
        f'<div class="sc"><div class="lb">Bobot fitur aktif</div>{bar_w}'
        f'<div class="legend"><span>Warna</span><span>HOG</span><span>Hu</span><span>LBP</span></div>'
        f'<div class="cap">Ubah bobot di panel pengaturan di atas.</div></div></div>', unsafe_allow_html=True)

    # ---- sepuluh hasil
    section("Sepuluh paling mirip", "Centang topeng yang memang mirip dengan foto Anda. Yang tidak dicentang dianggap tidak mirip.")
    top_score = max(results[0]["score"], 1e-6)
    picked = 0
    for start in range(0, len(results), 5):
        cols = st.columns(5, gap="small")
        for col, (n, r) in zip(cols, list(enumerate(results))[start:start + 5]):
            lead = max(contrib[r["id"]], key=contrib[r["id"]].get)
            note = f'<span class="dot" style="background:{GROUP_COLOR[lead]}"></span>{lead}'
            with col:
                uri = thumb_uri(r["thumb"]) if r["thumb"] and Path(r["thumb"]).exists() else ""
                st.markdown(tile(short(r["label"]), uri, n + 1, r["score"], n == 0, max(4, min(100, 100 * r["score"] / top_score)), note),
                            unsafe_allow_html=True)
                picked += st.checkbox("Mirip", key=f"rel_{sess.round}_{r['id']}")
        st.write("")
    how("<b>Cara membaca kartu.</b> Bar emas menunjukkan skor dibanding peringkat 1. Titik berwarna di kanan bawah menandai fitur yang paling menyumbang skor: "
        f"<span class='dot' style='background:{GOLD}'></span>warna, <span class='dot' style='background:{BLUE}'></span>garis (HOG), "
        f"<span class='dot' style='background:{LAV}'></span>siluet (Hu), <span class='dot' style='background:{TEAL}'></span>tekstur (LBP). "
        "Setelah menandai, tekan <b>Sempurnakan hasil</b>. Topeng yang sudah dinilai tidak ditampilkan lagi pada putaran berikutnya.")
    b1, b2, b3 = st.columns([2.2, 1.2, 1.2], gap="small")
    b1.markdown(f'<div style="padding-top:.45rem;color:var(--mute)">{picked} dipilih mirip, {len(results) - picked} tidak mirip</div>', unsafe_allow_html=True)
    b2.button("Sempurnakan hasil", type="primary", on_click=send_feedback, **FULL_BTN)
    csv = pd.DataFrame([{"Peringkat": n + 1, "Jenis": r["label"], "Skor": round(float(r["score"]), 4)} for n, r in enumerate(results)])
    b3.download_button("Unduh hasil (CSV)", csv.to_csv(index=False).encode("utf-8"), "hasil_pencarian_topeng.csv", "text/csv", **FULL_BTN)

    # ---- analisis
    section("Telusuri hasilnya", "Lihat jenis yang muncul, alasan peringkat, dan letak foto Anda di antara koleksi.")
    t2, t3, t4, t5 = st.tabs(["Jenis topeng", "Alasan peringkat", "Peta kedekatan", "Dampak umpan balik"])

    with t2:
        c1, c2 = st.columns([1, 1.1], gap="large")
        with c1:
            fig = pgo.Figure(pgo.Pie(labels=[short(x) for x, _ in cnt], values=[v for _, v in cnt], hole=0.62, sort=False,
                                   marker=dict(colors=CLASS_COLORS, line=dict(color="#FFFFFF", width=2)),
                                   textinfo="value", hovertemplate="%{label}: %{value} dari 10<extra></extra>"))
            fig.update_layout(annotations=[dict(text=f"<b>{short(name)}</b><br>{k} dari {len(results)}", showarrow=False,
                                                font=dict(size=15, color=INK))], showlegend=True)
            show(fig, 340)
        with c2:
            st.markdown(f'<div class="panel"><h4>{short(name)}</h4><div class="sub" style="margin:0">{DESC.get(name, "Jenis topeng pada koleksi ini.")}</div>'
                        f'<div class="cap" style="margin-top:.8rem">{verdict} Ini perkiraan berdasarkan kemiripan, bukan klasifikasi pasti. '
                        'Ringkasan karakter adalah gambaran umum dan sebaiknya dicek ke rujukan budaya.</div></div>', unsafe_allow_html=True)

    labels = [f"#{n + 1} {short(r['label'])}" for n, r in enumerate(results)]
    with t3:
        st.markdown('<div class="sub">Skor tiap topeng adalah jumlah kontribusi warna, garis (HOG), siluet (Hu), dan tekstur (LBP). '
                    'Bar ke kiri berarti fitur itu di bawah rata-rata koleksi.</div>', unsafe_allow_html=True)
        fig = pgo.Figure()
        for g in GROUPS:
            fig.add_bar(y=labels, x=[contrib[r["id"]][g] for r in results], name=g, orientation="h", marker_color=GROUP_COLOR[g],
                        hovertemplate="%{y}<br>" + g + ": %{x:.2f}<extra></extra>")
        fig.update_layout(barmode="relative", yaxis=dict(autorange="reversed"), xaxis_title="Kontribusi ke skor")
        show(fig, 400)
        pick = st.selectbox("Bandingkan satu hasil secara rinci", range(len(results)), format_func=lambda n: labels[n])
        r = results[pick]
        d1, d2, d3 = st.columns([1, 1, 1.6], gap="medium")
        d1.markdown(f'<div class="panel"><h4>Topeng Anda</h4><img class="pic" src="{uri_from_bgr(ex["crop_bgr"], 300)}"></div>', unsafe_allow_html=True)
        d2.markdown(f'<div class="panel"><h4>#{pick + 1} {short(r["label"])}</h4><img class="pic" src="{thumb_uri(r["thumb"]) if r["thumb"] else ""}"></div>',
                    unsafe_allow_html=True)
        with d3:
            vals = [float(zs[b][r["id"]]) for b in BLOCKS]
            fig = pgo.Figure(pgo.Bar(y=[BLOCK_NAME[b] for b in BLOCKS], x=vals, orientation="h",
                                   marker_color=[TEAL if v >= 0 else BRICK for v in vals], text=[f"{v:+.1f}" for v in vals],
                                   textposition="outside", hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
            fig.update_layout(title=dict(text="Kemiripan per fitur", font=dict(size=14)), yaxis=dict(autorange="reversed"),
                              xaxis_title="Simpangan baku di atas rata-rata koleksi")
            show(fig, 300)
        how("<b>Membaca grafik.</b> Angka +2 berarti topeng itu jauh lebih mirip dengan foto Anda pada fitur tersebut dibanding topeng "
            "koleksi pada umumnya. Semua fitur ikut menentukan peringkat sesuai bobotnya; grafik ini memperlihatkan kemiripan tiap fitur sebelum dibobot.")

    with t4:
        coords, comps, mu, var = pca_map(model, scen)
        qxy = (np.hstack([sess.qb[b] for b in BLOCKS]) - mu) @ comps.T
        labs = np.array(model.labels)
        fig = pgo.Figure()
        for kk, c in enumerate(sorted(set(labs))):
            m = labs == c
            fig.add_trace(pgo.Scattergl(x=coords[m, 0], y=coords[m, 1], mode="markers", name=short(c), opacity=0.6,
                                       marker=dict(size=5, color=CLASS_COLORS[kk % len(CLASS_COLORS)]), hovertemplate=short(c) + "<extra></extra>"))
        ids = [r["id"] for r in results]
        fig.add_trace(pgo.Scatter(x=coords[ids, 0], y=coords[ids, 1], mode="markers+text", name="10 hasil",
                                 text=[str(n + 1) for n in range(len(ids))], textposition="top center", textfont=dict(color=INK),
                                 marker=dict(size=15, symbol="circle-open", line=dict(width=2.5, color=INK))))
        fig.add_trace(pgo.Scatter(x=[qxy[0]], y=[qxy[1]], mode="markers", name="Foto Anda",
                                 marker=dict(size=22, symbol="star", color=GOLD, line=dict(width=2, color=INK))))
        fig.update_layout(xaxis=dict(showticklabels=False, title="Dimensi 1"), yaxis=dict(showticklabels=False, title="Dimensi 2"))
        show(fig, 520)
        how(f"<b>Catatan.</b> Setiap titik adalah satu citra koleksi, dan titik yang berdekatan memiliki fitur yang mirip. Klik nama jenis di legenda untuk menyembunyikannya. "
            f"Peta ini meringkas ribuan dimensi fitur menjadi dua, sehingga hanya {100 * var:.0f}% variasi data yang tergambar. "
            "Dua titik yang tampak berdekatan belum tentu benar-benar dekat, tetapi kelompok yang jelas terpisah biasanya memang berbeda.")

    with t5:
        if st.session_state["hist"]:
            st.markdown('<div class="sub">Jumlah hasil yang Anda tandai mirip pada tiap putaran. Jika umpan balik bekerja, angkanya cenderung naik.</div>', unsafe_allow_html=True)
            h = pd.DataFrame(st.session_state["hist"])
            fig = pgo.Figure(pgo.Bar(x=[f"Putaran {p}" for p in h["Putaran"]], y=h["Mirip"], marker_color=GOLD, text=h["Mirip"], textposition="outside"))
            fig.update_layout(yaxis=dict(range=[0, TOP_K + 1], title="Dari 10 hasil"))
            show(fig, 300)
        else:
            how("<b>Belum ada umpan balik.</b> Centang topeng yang mirip lalu tekan <b>Sempurnakan hasil</b>. Grafik dampaknya muncul di sini.")


# ------------------------------------------------------------------ halaman: cara kerja
def page_how():
    section("Dari foto ke hasil", "Lima tahap yang sama dijalankan untuk setiap foto yang diunggah.")
    st.markdown('<div class="steps">' + "".join(f'<div class="step"><b>{t}</b><span>{d}</span></div>' for t, d in FLOW) + "</div>", unsafe_allow_html=True)
    section("Empat fitur yang dipakai")
    st.markdown(
        '<table class="t"><tr><th>Fitur</th><th>Menangkap</th><th>Dimensi</th><th>Cara hitung</th></tr>'
        '<tr><td>Warna (HSV)</td><td>Sebaran warna dan kecerahan di area topeng</td><td>256</td><td>Histogram 16×4×4 pada kanal H, S, V</td></tr>'
        '<tr><td>Garis dan kontur (HOG)</td><td>Arah tepi: alis, hidung, mulut, hiasan</td><td>1764</td><td>9 arah, sel 16×16, blok 2×2</td></tr>'
        '<tr><td>Siluet (Hu Moments)</td><td>Bentuk luar topeng, tidak terpengaruh posisi dan ukuran</td><td>7</td><td>Tujuh momen invarian dari siluet, skala log</td></tr>'
        '<tr><td>Tekstur (LBP)</td><td>Pola permukaan halus seperti ukiran</td><td>236</td><td>Uniform LBP (P=8, R=1) pada grid 2×2 sel</td></tr></table>', unsafe_allow_html=True)
    section("Rumus yang dipakai")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Skor kemiripan.** Tiap fitur *b* dibandingkan dengan cosine, dibakukan per kueri, lalu dijumlahkan menurut bobot *w*.")
        st.latex(r"S(q,g)=\sum_{b\in\{HSV,HOG,Hu,LBP\}} w_b \cdot z\!\left(\cos(q_b,g_b)\right)")
    with c2:
        ro = model.meta.get("rocchio", {"alpha": 1.0, "beta": 0.75, "gamma": 0.15})
        st.markdown(f"**Umpan balik Rocchio.** Kueri baru digeser ke rata-rata hasil yang mirip (P) dan menjauh dari yang tidak mirip (N). "
                    f"Nilai: α = {ro['alpha']}, β = {ro['beta']}, γ = {ro['gamma']}.")
        st.latex(r"q'=\alpha\,q+\beta\,\overline{P}-\gamma\,\overline{N}")
    section("Istilah yang muncul")
    how("<b>Skor.</b> Bukan persentase. Semakin tinggi semakin mirip, dan nilainya hanya bermakna untuk membandingkan hasil pada pencarian yang sama.<br>"
        "<b>Bobot.</b> Menentukan seberapa besar tiap fitur memengaruhi skor. Bobot awal dipilih dari data validasi di notebook.<br>"
        "<b>Residual ranking.</b> Topeng yang sudah Anda nilai dikeluarkan dari putaran berikutnya, supaya yang muncul selalu citra baru.<br>"
        "<b>Segmentasi otomatis.</b> Foto Anda tidak punya kotak anotasi, jadi topeng dicari sendiri oleh GrabCut. Pada foto berlatar ramai, tahap ini bisa meleset dan hasil pencarian ikut menurun.")
    st.button("Coba dengan foto Anda", type="primary", key="how_go", on_click=goto, args=("Pencarian",))


# ------------------------------------------------------------------ halaman: performa
def pct(x, d=1):
    return "-" if x is None else f"{x:.{d}f}".replace(".", ",") + "%"


def sgn(x, d=2):
    return "-" if x is None else f"{x:+.{d}f}".replace(".", ",")


SCEN_SHORT = {"s1_resize_saja": "Skenario 1\nhanya resize", "s2_praproses_penuh": "Skenario 2\npra-proses penuh",
              "s2b_praproses_otomatis": "Skenario 2b\ntanpa anotasi"}


def page_perf():
    P = get_perf()
    if not P:
        st.info(f"Ringkasan performa belum ada. Berkas `performance.json` tidak ditemukan di `{model_dir}`. "
                "Pastikan notebook yang dijalankan adalah `citra_local.ipynb` versi terbaru sampai sel 15c, dan folder model itu yang dipakai aplikasi.")
        return
    S = P["scenarios"]
    s2, s2b = S.get("s2_praproses_penuh") or {}, S.get("s2b_praproses_otomatis") or {}
    section("Seberapa baik modelnya?", "Angka berikut dibaca langsung dari hasil evaluasi notebook pada data uji. Model dilatih pada data latih, lalu diukur pada data uji.")
    fd = P["feedback_diff"]
    cards = []
    if s2.get("model2"):
        cards += [(pct(s2["model2"]["P@10"]), "P@10 Model 2", f"Skenario 2. Baseline: {pct(s2['baseline']['P@10'])}."),
                  (pct(s2["model2"]["mAP"]), "mAP ketat", f"Skenario 2. Baseline: {pct(s2['baseline']['mAP'])}.")]
    cards.append((sgn(fd["diff"], 1), "poin mAP dari umpan balik",
                  f"Putaran {P['feedback_rounds']} dibanding kontrol. CI95 {sgn(fd['lo'], 1)} sampai {sgn(fd['hi'], 1)}."))
    if s2b.get("model2"):
        cards.append((pct(s2b["model2"]["P@10"]), "P@10 tanpa kotak anotasi", "Kondisi pengguna sebenarnya (Skenario 2b)."))
    st.markdown('<div class="kpis">' + "".join(f'<div class="kpi"><b>{b}</b><span>{t}</span><small>{s}</small></div>' for b, t, s in cards) + "</div>",
                unsafe_allow_html=True)
    how("<b>P@10</b> adalah rata-rata persentase topeng sejenis di 10 hasil teratas. <b>mAP</b> menilai seberapa awal semua topeng sejenis muncul di urutan. "
        "mAP lebih rendah dari P@10 karena tiap jenis punya ratusan citra, sehingga mustahil semuanya masuk 10 teratas. "
        f"Bobot tiap fitur pada Model 1 dan Model 2 minimal {100 * P['min_weight_block']:.0f}%, jadi LBP dan Hu selalu ikut dihitung.")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Model usulan lawan baseline pada tiap skenario**")
        keys = [k for k in SCEN_SHORT if k in S and S[k].get("model2")]
        sk = [SCEN_SHORT[k] for k in keys]
        fig = pgo.Figure()
        for nm, key, colr in (("Baseline [16]", "baseline", SAGE), ("Model 1", "model1", BLUE), ("Model 2", "model2", MAROON)):
            fig.add_bar(x=sk, y=[S[k][key]["mAP"] for k in keys], name=nm, marker_color=colr,
                        text=[f"{S[k][key]['mAP']:.1f}" for k in keys], textposition="outside")
        top = max([S[k][m]["mAP"] for k in keys for m in ("baseline", "model1", "model2")] or [1])
        fig.update_layout(barmode="group", yaxis_title="mAP ketat (%)", yaxis_range=[0, top * 1.2])
        show(fig, 340)
    with c2:
        st.markdown(f"**Kontribusi tiap fitur** ({SCEN_SHORT.get(P['ablation_scenario'], P['ablation_scenario']).replace(chr(10), ' ')}, mAP ketat)")
        rows = [("Acak", P["random"]["mAP"])] + [(r["name"].replace(" (bobot validasi)", "\n(bobot validasi)").replace(" (bobot sama)", "\n(bobot sama)")
                                                  .replace("Model 1: ", "Model 1\n").replace("Model 2: ", "Model 2\n")
                                                  .replace("Model 2b (tambahan): ", "Model 2b\n"), r["mAP"]) for r in P["ablation"]]
        rows.sort(key=lambda t: t[1])
        names, vals = [r[0] for r in rows], [r[1] for r in rows]
        cols = [MAROON if n.startswith("Model 2\n") else SAGE for n in names]
        fig = pgo.Figure(pgo.Bar(y=names, x=vals, orientation="h", text=[f"{v:.1f}" for v in vals], textposition="outside", marker_color=cols))
        fig.update_layout(xaxis_range=[0, max(vals) * 1.2], xaxis_title="mAP ketat (%)")
        show(fig, 420)

    section("Per jenis topeng", "P@10 pada Skenario 2 (data uji). Jenis dengan wajah yang khas lebih mudah ditemukan.")
    pc_ = sorted(P["per_class"], key=lambda r: -(r["model2"] or 0))
    fig = pgo.Figure()
    fig.add_bar(x=[short(r["label"]) for r in pc_], y=[r["baseline"] for r in pc_], name="Baseline [16]", marker_color=SAGE)
    fig.add_bar(x=[short(r["label"]) for r in pc_], y=[r["model2"] for r in pc_], name="Model 2", marker_color=MAROON)
    fig.update_layout(barmode="group", yaxis_title="P@10 (%)", yaxis_range=[0, 105])
    show(fig, 380)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        section("Efek umpan balik", f"{P['feedback_rounds']} putaran Rocchio dibanding kontrol tanpa umpan balik pada galeri sisa yang sama besar.")
        fb = P["feedback"]
        r = [f"Putaran {x}" for x in fb["rounds"]]
        fig = pgo.Figure()
        fig.add_scatter(x=r, y=fb["rf_mAP"], name="Dengan umpan balik", mode="lines+markers", line=dict(color=GOLD, width=3))
        fig.add_scatter(x=r, y=fb["control_mAP"], name="Kontrol", mode="lines+markers", line=dict(color=SAGE, width=3, dash="dot"))
        fig.update_layout(yaxis_title="mAP ketat (%)")
        show(fig, 320)
    with c2:
        rb = P["robust"]
        section("Ketahanan terhadap gangguan", f"mAP ketat ({rb['scenario']}) setelah foto kueri diubah.")
        fig = pgo.Figure()
        for nm, key, colr in (("Baseline [16]", "baseline", SAGE), ("Model 1", "model1", BLUE), ("Model 2", "model2", MAROON)):
            fig.add_bar(x=rb["cases"], y=rb[key], name=nm, marker_color=colr)
        fig.update_layout(barmode="group", yaxis_title="mAP ketat (%)")
        show(fig, 320)

    section("Pemeriksaan klaim", "Hanya klaim berstatus didukung yang aman dinyatakan sebagai peningkatan (interval kepercayaan 95%).")
    rows = "".join(f'<tr><td>{c["text"]}</td><td>{sgn(c["diff"])} ({sgn(c["lo"])} sampai {sgn(c["hi"])})</td>'
                   f'<td><span class="tag {"ok" if c["ok"] else "no"}">{"Didukung" if c["ok"] else "Tidak terbukti"}</span></td></tr>'
                   for c in P["claims"])
    st.markdown('<table class="t"><tr><th>Klaim</th><th>Selisih mAP (poin)</th><th>Status</th></tr>' + rows + "</table>", unsafe_allow_html=True)
    how("<b>Yang perlu diingat.</b> Keunggulan model bisa menyusut saat foto diperkecil atau dipotong. Kinerja turun pada foto berlatar ramai atau topeng "
        "yang terpotong, dan jenis yang mirip seperti ketiga Barong sulit dibedakan hanya dari fitur visual.")


# ------------------------------------------------------------------ halaman: koleksi
def page_coll():
    df = model.gallery
    section("Isi koleksi", f"{idr(len(df))} citra dari {df['label'].nunique()} jenis topeng.")
    if "split" in df:
        ct = pd.crosstab(df["label"], df["split"])
        ct = ct.loc[ct.sum(axis=1).sort_values().index]
        fig = pgo.Figure()
        for k, s in enumerate(ct.columns):
            fig.add_bar(y=[short(i) for i in ct.index], x=ct[s], name=str(s), orientation="h", marker_color=[GOLD, BLUE, LAV, SAGE][k % 4])
        fig.update_layout(barmode="stack", xaxis_title="Jumlah citra")
    else:
        vc = df["label"].value_counts().sort_values()
        fig = pgo.Figure(pgo.Bar(y=[short(i) for i in vc.index], x=vc.values, orientation="h", marker_color=GOLD))
    show(fig, 470)
    section("Jelajahi jenis topeng", "Pilih satu jenis untuk melihat contoh citranya.")
    cl = sorted(df["label"].unique())
    f1, f2 = st.columns([3, 1], gap="medium")
    sel = f1.selectbox("Jenis", cl, format_func=short, label_visibility="collapsed")
    seed = f2.number_input("Acak contoh", 0, 999, 0, help="Ganti angka untuk melihat contoh lain.")
    ids = np.flatnonzero(df["label"].to_numpy() == sel).tolist()
    sample = random.Random(int(seed)).sample(ids, min(10, len(ids)))
    if sel in DESC:
        how(DESC[sel])
    for s0 in range(0, len(sample), 5):
        for col, i in zip(st.columns(5, gap="small"), sample[s0:s0 + 5]):
            col.markdown(tile(short(sel), thumb_of(i)), unsafe_allow_html=True)
        st.write("")


# ------------------------------------------------------------------ halaman: kontak
MAIL_TO = "sofyan35142@webmail.umm.ac.id"
INSTITUSI = "Universitas Muhammadiyah Malang"
DEVS = [("Mukhamad Sofyan", "202310370311135"),
        ("Rizqullah Zuhayr Alfito Khan", "202310370311124"),
        ("Luqmanul Hakim", "202310370311141")]
MAP_Q = "Universitas+Muhammadiyah+Malang+Kampus+3"
MAP_URL = f"https://www.google.com/maps/search/?api=1&query={MAP_Q}"


def _initials(name):
    w = [x for x in name.split() if x]
    return (w[0][0] + (w[-1][0] if len(w) > 1 else "")).upper() if w else "?"


def page_kontak():
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        with keyed_container("kform"):
            with st.form("kontak_form", border=False):
                nama = st.text_input("Nama")
                email = st.text_input("Email Anda")
                pesan = st.text_area("Pesan, saran, atau laporan masalah", height=170)
                ok = st.form_submit_button("Siapkan email", type="primary")
            if ok:
                if not (nama.strip() and pesan.strip()):
                    st.warning("Nama dan pesan wajib diisi.")
                else:
                    from urllib.parse import quote
                    body = f"Nama: {nama}\nEmail: {email}\n\n{pesan}"
                    st.link_button("Buka di aplikasi email", f"mailto:{MAIL_TO}?subject={quote('[Tapel] Pesan dari ' + nama)}&body={quote(body)}", **_full(st.link_button))
    with right:
        st.markdown(
            f'<div class="kcard"><div class="icon" style="--c:#6E1B30;--tint:#F3E1E6"><svg viewBox="0 0 24 24">{ICONS["mail"]}</svg></div>'
            f'<div><b>Email</b><a href="mailto:{MAIL_TO}">{MAIL_TO}</a></div></div>'
            f'<div class="kcard"><div class="icon" style="--c:#6E1B30;--tint:#F3E1E6"><svg viewBox="0 0 24 24">{ICONS["pin"]}</svg></div>'
            f'<div><b>Institusi</b><span>{INSTITUSI}</span></div></div>', unsafe_allow_html=True)
        mp = (f'<iframe src="https://www.google.com/maps?q={MAP_Q}&output=embed" width="100%" height="300" style="border:0;border-radius:18px" '
              'loading="lazy" referrerpolicy="no-referrer-when-downgrade" allowfullscreen></iframe>')
        if hasattr(st, "iframe"):
            st.iframe(mp, height=310)
        else:
            components.html(mp, height=310)
        st.markdown(f'<a class="maplink" href="{MAP_URL}" target="_blank">Buka di Google Maps ↗</a>', unsafe_allow_html=True)

    st.write("")
    center_head("TIM", "Pengembang", "")
    st.markdown('<div class="devs">' + "".join(
        f'<div class="dev"><div class="av">{_initials(n)}</div><b>{n}</b><span>NIM {nim}<br>{INSTITUSI}</span></div>' for n, nim in DEVS) + "</div>", unsafe_allow_html=True)


FX_JS = """<script>
(function(){
 var w=window.parent,d=w.document;
 var SEL='.icards>*,.fcards>*,.ccards>*,.kpis>*,.steps>*,.five>*,.tips>*,.sumrow>*,.mk,.how,.ch,.facts>*,.panel,table.t,.stepper,.foot .col';
 try{if(w.__tapelIO)w.__tapelIO.disconnect();if(w.__tapelMO)w.__tapelMO.disconnect();}catch(e){}
 var io=new w.IntersectionObserver(function(es){es.forEach(function(e){
   if(e.isIntersecting){var el=e.target;el.classList.add('in');io.unobserve(el);
     setTimeout(function(){el.classList.add('done')},1100);}});},{threshold:.1,rootMargin:'0px 0px -6% 0px'});
 w.__tapelIO=io;
 function scan(){d.querySelectorAll(SEL).forEach(function(el){
   if(!el.classList.contains('rv')){
     var i=el.parentNode?Array.prototype.indexOf.call(el.parentNode.children,el):0;
     el.style.setProperty('--d',((i%6)*80)+'ms');el.classList.add('rv');}
   if(!el.classList.contains('in'))io.observe(el);});}
 var t=null;
 function later(){if(t)return;t=w.requestAnimationFrame(function(){t=null;scan();});}
 w.__tapelMO=new w.MutationObserver(later);
 w.__tapelMO.observe(d.body,{childList:true,subtree:true});
 scan();
 /* header mengecil saat digulir; dua batas berbeda supaya tidak berkedip */
 if(w.__tapelGulir)d.removeEventListener('scroll',w.__tapelGulir,true);
 w.__tapelGulir=function(e){var m=e.target;if(!m||!m.matches||!m.matches('[data-testid="stMain"]'))return;
   if(m.scrollTop>80)d.body.setAttribute('data-gulir','1');else if(m.scrollTop<20)d.body.removeAttribute('data-gulir');};
 d.addEventListener('scroll',w.__tapelGulir,true);
})();
</script>"""


EXTRA_JS = """<script>
(function(){
 var w=window.parent,d=w.document;
 var reduce=w.matchMedia('(prefers-reduced-motion:reduce)').matches;

 /* ---- bilah progres gulir ---- */
 var old=d.getElementById('tapel-prog');if(old)old.remove();
 var bar=d.createElement('div');bar.id='tapel-prog';d.body.appendChild(bar);
 if(w.__tapelProg)d.removeEventListener('scroll',w.__tapelProg,true);
 w.__tapelProg=function(e){var m=e.target;if(!m||!m.matches||!m.matches('[data-testid="stMain"]'))return;
   var h=m.scrollHeight-m.clientHeight;bar.style.width=(h>0?100*m.scrollTop/h:0)+'%';};
 d.addEventListener('scroll',w.__tapelProg,true);

 /* ---- sorot kursor pada kartu ---- */
 if(w.__tapelPM)d.removeEventListener('pointermove',w.__tapelPM,true);
 w.__tapelPM=function(e){var c=e.target.closest&&e.target.closest('.mk,.icard,.fc,.cc,.kpi');if(!c)return;
   var r=c.getBoundingClientRect();c.style.setProperty('--mx',(e.clientX-r.left)+'px');c.style.setProperty('--my',(e.clientY-r.top)+'px');};
 d.addEventListener('pointermove',w.__tapelPM,true);

 /* ---- hitung naik pada angka ---- */
 function fmt(v,dec,thou){var s=v.toFixed(dec);var p=s.split('.');
   if(thou)p[0]=p[0].replace(/\\B(?=(\\d{3})+(?!\\d))/g,'.');return dec?p[0]+','+p[1]:p[0];}
 function ease(t){return 1-Math.pow(1-t,3);}
 function count(el){
   if(el.getAttribute('data-cu'))return;el.setAttribute('data-cu','1');if(reduce)return;
   var t=el.textContent.trim(),pre='',post='',num,dec=0,thou=false,dot=false,m;
   if((m=t.match(/^skor (-?\\d+)\\.(\\d+)$/))){pre='skor ';num=parseFloat(m[1]+'.'+m[2]);dec=m[2].length;dot=true;}
   else if((m=t.match(/^([+\\-]?)([\\d.]+)(?:,(\\d+))?(%?)$/))){
     pre=m[1]==='-'?'-':(m[1]==='+'?'+':'');post=m[4];thou=m[2].indexOf('.')>-1&&!m[3];
     num=parseFloat(m[2].replace(/\\./g,'')+(m[3]?'.'+m[3]:''));dec=m[3]?m[3].length:0;}
   else return;
   if(isNaN(num))return;
   var t0=null,dur=1100;
   function out(v){var s=dot?v.toFixed(dec):fmt(v,dec,thou);return pre+s+post;}
   function step(ts){if(t0===null)t0=ts;var p=Math.min((ts-t0)/dur,1);el.textContent=out(num*ease(p));
     if(p<1)w.requestAnimationFrame(step);else el.textContent=out(num);}
   el.textContent=out(0);w.requestAnimationFrame(step);
 }
 try{if(w.__tapelCU)w.__tapelCU.disconnect();if(w.__tapelCM)w.__tapelCM.disconnect();}catch(e){}
 var cio=new w.IntersectionObserver(function(es){es.forEach(function(e){
   if(e.isIntersecting){cio.unobserve(e.target);count(e.target);}});},{threshold:.4});
 w.__tapelCU=cio;
 function scan(){d.querySelectorAll('.kpi b,.facts b,.mk-score span:first-child').forEach(function(el){
   if(!el.getAttribute('data-cu')&&!el.getAttribute('data-cw')){el.setAttribute('data-cw','1');cio.observe(el);}});}
 var tt=null;
 w.__tapelCM=new w.MutationObserver(function(){if(tt)return;tt=w.requestAnimationFrame(function(){tt=null;scan();});});
 w.__tapelCM.observe(d.body,{childList:true,subtree:true});
 scan();
})();
</script>"""


def scroll_top():
    """Setiap pindah halaman lewat tombol, kembali ke paling atas."""
    n = st.session_state.get("_nav_count", 0)
    if not n:
        return
    # nomor urut membuat isi skrip berubah, sehingga dijalankan lagi pada tiap perpindahan
    js = (f"<script>/* {n} */var d=window.parent.document;"
          "var m=d.querySelector('[data-testid=\\\"stMain\\\"]');if(m)m.scrollTo(0,0);window.parent.scrollTo(0,0);"
          "d.body.removeAttribute('data-gulir');"
          "if(!window.parent.matchMedia('(prefers-reduced-motion:reduce)').matches)"
          "d.querySelectorAll('.st-key-hero>*,.st-key-pagehead>*,.st-key-body>*').forEach(function(el){"
          "el.animate([{opacity:0,transform:'translateY(24px)'},{opacity:1,transform:'none'}],{duration:500,easing:'ease-out'});});</script>")
    if hasattr(st, "iframe"):
        st.iframe(js, height=1)
    else:
        components.html(js, height=0)


# ------------------------------------------------------------------ jalankan halaman terpilih
render_topbar()
_page = st.session_state["nav"]
_funcs = {"Pencarian": page_search, "Jenis": page_coll, "Cara Kerja": page_how, "Riset": page_perf, "Kontak": page_kontak}
if _page == "Beranda":
    page_home()
else:
    pagehead(_page)
    with keyed_container("body"):
        _funcs[_page]()
footer()
with keyed_container("fx"):
    if hasattr(st, "iframe"):          # Streamlit baru: components.html sudah ditinggalkan
        st.iframe(FX_JS, height=1)
    else:
        components.html(FX_JS, height=0)
    if hasattr(st, "iframe"):
        st.iframe(EXTRA_JS, height=1)
    else:
        components.html(EXTRA_JS, height=0)
    scroll_top()