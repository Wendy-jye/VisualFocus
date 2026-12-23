import io
from pathlib import Path
from transalnet_static import load_transalnet, predict_transalnet
from deepgaze_iie import load_iie, predict_iie
from unisal_static import load_unisal, predict_unisal
from combined import summarize
from color_analysis import color_map

import streamlit as st
from PIL import Image
from predict import read, render

st.set_page_config(page_title="VisualFocus", layout="wide")
st.markdown("""
<style>
/* Reserve a slot between the running indicator and Deploy. */
[data-testid="stAppDeployButton"] { margin-left: 8rem; }
.st-key-langbar {
    position: fixed;
    top: 1.25rem;
    right: 7.8rem;
    width: max-content;
    height: 2rem;
    display: flex;
    justify-content: center;
    z-index: 999990;
}
.st-key-langbar [role="radiogroup"] {flex-wrap: nowrap; gap: 0; align-items: center;}
.st-key-langbar label[data-baseweb="radio"] {margin: 0; white-space: nowrap; cursor: pointer;}
.st-key-langbar label[data-baseweb="radio"] > div:first-child {display: none;}
.st-key-langbar label[data-baseweb="radio"] > div:last-child {padding: 0;}
.st-key-langbar label p {font-size: 14px; line-height: 2rem; opacity: .72;}
.st-key-langbar label:has(input:checked) p, .st-key-langbar label:hover p {opacity: 1; font-weight: 600;}
.st-key-langbar label:has(input:focus-visible) {outline: 2px solid currentColor;}
.st-key-langbar label[data-baseweb="radio"]:first-child::after {
    content: "|"; font-size: 14px; margin: 0 .5rem; opacity: .45;
}
@media (max-width: 450px) {
    [data-testid="stAppDeployButton"] {margin-left: 0;}
    .st-key-langbar {right: auto; left: .6rem;}
    [data-testid="stToolbar"] {max-width: calc(100vw - 8rem);}
}
</style>
""", unsafe_allow_html=True)
language = st.container(key="langbar")
st.title("VisualFocus")
english = language.radio("语言 / Language", ["English", "中文"], horizontal=True,
                         label_visibility="collapsed", key="header_language") == "English"


def tr(zh, en):
    return en if english else zh


# Streamlit recreates widgets when translated labels change.
if st.session_state.get("last_language",english) != english:
    for key in ("single_model","color_mode","sample_pair"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
st.session_state.last_language = english

selector, source_col = st.columns(2)
mode = selector.radio(tr("预测模型","Model"), ["TranSalNet","UNISAL","DeepGaze IIE"], horizontal=True, key="single_model")
enabled = source_col.radio(tr("色彩分析","Color analysis"), [True, False],
                           format_func=lambda value: tr("开启","On") if value else tr("关闭","Off"),
                           horizontal=True, key="color_mode")
get_transalnet = st.cache_resource(load_transalnet)
get_unisal = st.cache_resource(load_unisal)
get_iie = st.cache_resource(load_iie)
sample_dir = Path(__file__).resolve().parent / "samples"
pairs = {"coast": ("coast", "sunset"), "hotpot": ("poster-a", "poster-b")}
labels = {
    "": tr("上传自己的图片", "Use my own images"),
    "coast": tr("海边人像 · 自然色调 vs 红色调", "Coast · Natural vs. red tones"),
    "hotpot": tr("火锅海报 · 版式 A vs 版式 B", "Hot pot · Layout A vs. Layout B"),
}
available = [""] + [k for k, names in pairs.items()
                    if all((sample_dir / (n + ".jpg")).is_file() for n in names)]
choice = st.selectbox(tr("对比样本","Sample pair"), available, format_func=labels.get,
                      key="sample_pair") if len(available)>1 else ""
def upload_pair():
    files = []
    for side,col in zip("AB",st.columns(2)):
        col.markdown(f"**{tr('图片','Photo')} {side}**")
        files.append(col.file_uploader(f"Photo {side}", label_visibility="collapsed",
                     type=["jpg","jpeg","jfif","png","webp"],key=f"upload_{side}"))
    return files


if choice:
    with st.expander(tr("已上传的图片 · 选择「上传自己的图片」查看", "Your uploads · Select “Use my own images” to view")):
        upload_pair()
    uploads = [sample_dir / (n + ".jpg") for n in pairs[choice]]
    captions = {"coast": (tr("自然色调","Natural tones"), tr("红色调","Red tones")),
                "hotpot": (tr("版式 A","Layout A"), tr("版式 B","Layout B"))}[choice]
else:
    st.caption(tr("可上传一张照片，或并排对比两张。支持 JPG、PNG 和 WebP，最多 6400 万像素。",
                  "Analyze one photo or compare two side by side. JPG, PNG or WebP, up to 64 megapixels."))
    uploads = upload_pair()


def analyze(side, file, model_name):
    cache = f"views_share_v3_{side}"
    if file is None:
        st.session_state.pop(cache, None)
        return
    identity = (model_name, str(file) if isinstance(file, Path) else file.file_id)
    previous = st.session_state.get(cache)
    if previous and previous[0] == identity:
        if previous[1] == enabled:
            return previous[3]
        return build(cache,identity,previous[2])
    st.session_state.pop(cache, None)
    try:
        rgb = read(file)
    except Image.DecompressionBombError:
        st.error(tr(f"照片 {side} 超过 6400 万像素，请缩小尺寸。",f"Photo {side} exceeds 64 megapixels. Resize it and try again."))
        return
    except OSError:
        st.error(tr(f"照片 {side} 无法解码，请检查文件是否完整。", f"Could not decode photo {side}. Check the file."))
        return
    except ValueError as exc:
        st.error(tr(f"照片 {side} 读取失败。{exc}", f"Check photo {side}. Use a valid JPG, PNG or WebP up to 64 megapixels."))
        return
    ai = []
    try:
        if model_name == "TranSalNet":
            prob = predict_transalnet(rgb,get_transalnet())
        elif model_name == "UNISAL":
            prob = predict_unisal(rgb,get_unisal())
        elif model_name == "DeepGaze IIE":
            with st.spinner(tr(f"正在分析图片 {side}…", f"Analyzing photo {side}…")):
                prob = predict_iie(rgb,get_iie())
        else:
            raise ValueError(model_name)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        st.error(f"{model_name} · {exc}")
        return
    _, _, overlay, _, peak = render(rgb,prob,ai)
    return build(cache, identity, (rgb,prob,ai,overlay,peak))


def build(cache,identity,base):
    rgb,prob,ai,overlay,peak = base
    colors = [] if enabled else None
    colored = color_map(rgb,colors)[0] if enabled else None
    (marked, boxes), (summary, joint), stats = summarize(rgb,prob,ai,colors)
    images = dict(combined=summary,regions=marked,color=colored,original=rgb,overlay=overlay)
    result = (images,boxes,peak,stats,joint)
    st.session_state[cache] = (identity,enabled,base,result)
    return result


def display(side, result, name):
    if result is None:
        st.info(tr(f"上传照片 {side} 或选择样本",f"Upload photo {side} or select a sample."))
        return
    is_tran = mode == "TranSalNet"
    images, boxes, peak, stats, joint = result
    img = images[name]
    st.image(img, use_container_width=True)
    if name == "regions":
        if not boxes:
            st.caption(tr("没有明显 AI 亮点","No clear AI highlights."))
        for rank, (_, att, _, mass) in enumerate(boxes, 1):
            st.progress(att, text=f"{rank} · {tr('注意力对比度','Attention contrast')} {100*att:.1f} / 100")
            label = tr("显著性占比","Saliency share") if is_tran else tr("预测注意力占比","Predicted attention share")
            st.caption(f"{label} {mass:.1%}")
    if name == "combined":
        if not joint:
            st.caption(tr("没有明显候选区域","No clear highlights."))
        else:
            lines = [tr("| 编号 | 注意力 | 色彩 | 预测占比 |","| ID | Attention | Color | Share |"),"|:---|---:|---:|---:|"]
            for rank,(source,att,col,mass) in enumerate(joint,1):
                label = tr(source,{"AI":"AI","色彩":"Color","共同":"Both"}[source])
                lines.append(f"| **{rank}** {label} | {att*100:.1f} | {col*100:.1f} | {mass:.1%} |")
            st.markdown("\n".join(lines))
    if name == "color":
        if not stats:
            st.caption(tr("没有明显色彩亮点","No clear color highlights."))
        for rank,(strength,area,ds,dv) in enumerate(stats,1):
            st.progress(strength,text=f"{rank} · {tr('与周围差异','Contrast')} {100*strength:.1f} / 100 · {tr('面积','Area')} {area:.1%}")
            st.caption(tr(f"饱和度 {ds:+.1f}　明度 {dv:+.1f}（百分点）",f"Saturation {ds:+.1f} · Value {dv:+.1f} (percentage points)"))
    if name == "overlay":
        st.caption(tr(f"白圈标出预测峰值 {peak}。热图按各图峰值分别着色。",
                      f"The white ring marks the predicted peak {peak}. Heat colors are scaled separately for each photo."))
    if name != "original":
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        st.download_button(tr(f"保存 {side} 图",f"Save {side}"),buf.getvalue(),f"{side}_{mode}_{name}.png","image/png",key=f"{side}_{name}",on_click="ignore")


results = [analyze(side,file,mode) for side,file in zip("AB",uploads)]
views = {}
if enabled:
    views["combined"] = tr("综合亮点","Combined")
views["regions"] = tr("AI 亮点","AI highlights")
if enabled:
    views["color"] = tr("色彩亮点","Color highlights")
views["preview"] = tr("原图与热力图","Original & heatmap")

for tab, name in zip(st.tabs(list(views.values())), views):
    with tab:
        if name == "preview":
            for view, label in [("original",tr("原图","Original")),
                                ("overlay",tr("热力图叠加","Heatmap overlay"))]:
                for i,(side,col,result) in enumerate(zip("AB",st.columns(2),results)):
                    with col:
                        title = captions[i] if choice else side
                        st.markdown(f"**{label} · {title}**")
                        display(side,result,view)
            continue
        if name == "combined":
            st.caption(tr("金色 · AI　　青色 · 色彩　　紫色 · 共同发现。按占比降序，最多显示 4 个。",
                          "Gold · AI    Cyan · Color    Purple · Both. Top 4 by Share, highest first."))
        if name == "regions":
            st.caption(tr("进度条越长，区域内的预测注意力密度比周围高得越明显。",
                          "Longer bars indicate stronger predicted attention relative to the surrounding area."))
        if name == "color":
            st.caption(tr("正值表示区域比周围更鲜艳或更亮。","Positive values mean higher saturation or brightness than the surroundings."))
        for i,(side,col,result) in enumerate(zip("AB",st.columns(2),results)):
            with col:
                if choice:
                    st.markdown(f"**{captions[i]}**")
                display(side,result,name)
        if name in ("combined","regions","color"):
            with st.expander(tr("如何理解评分？","How to read the scores")):
                if name != "color":
                    st.markdown(tr("**注意力** 衡量区域内的平均预测强度比周围高多少。即使一个小区域很突出，它在整张图中的占比也可能很低。",
                                   "**Attention** measures how much a region stands out from its surroundings in the model’s prediction. A small detail can stand out sharply yet have a low Share."))
                if name != "regions":
                    st.markdown(tr("**色彩** 衡量区域与周围在饱和度和明度上的差异，两者权重相同，不考虑色相。",
                                   "**Color** measures local contrast in saturation and brightness, giving both equal weight and ignoring hue."))
                if name != "color":
                    st.markdown(tr("**占比** 是轮廓内预测值之和占全图预测总量的百分比。它只取自模型热力图，不加入色彩评分，也不代表实际观看人数比例。",
                                   "**Share** is the percentage of the model’s total saliency inside the outline. It comes solely from the heatmap, so it excludes the Color score and does not represent a percentage of viewers."))
                if name == "combined":
                    st.caption(tr("当重叠部分覆盖较小区域的 45% 或以上时，优先合并重叠率最高的配对。紫色区域的两项评分分别取平均，计算占比时重叠部分只算一次。",
                                  "When at least 45% of the smaller region overlaps, the closest matches merge first. Purple regions average each score across the pair and count the overlap once for Share."))
