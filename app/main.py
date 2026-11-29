"""Giao diện demo Streamlit.   Chạy:  streamlit run app/main.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.matching.component_matching import MatchParams, Status
from src.pipeline import Inspector
from src.reference.board import ReferenceBoard, Component, load_class_names
from src.reference.builder import build_reference, save_reference

st.set_page_config(page_title="PCB Inspection", layout="wide")
CLASSES = load_class_names()
SAMPLES = ROOT / "samples"

STATUS_ICON = {"PASS": "✅", "MISSING": "❌", "EXTRA": "➕", "WRONG_TYPE": "🔀",
               "WRONG_POSITION": "↔️", "UNCERTAIN": "❓"}


@st.cache_resource(show_spinner="Đang nạp model YOLOv8...")
def get_detector(weights: str, tile: int):
    from src.detection.detector import YoloDetector
    return YoloDetector(weights, tile=tile)


def read_upload(f) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Cấu hình")
mode = st.sidebar.radio("Nguồn detection", ["YOLOv8 (model thật)", "Demo: detection mô phỏng (samples/)"])
if mode.startswith("Demo"):
    st.sidebar.info("Chế độ demo dùng bo MÔ PHỎNG trong samples/. Nhớ đổi file cấu hình bên dưới về samples/pcb_reference.json.")
weights = st.sidebar.text_input("Đường dẫn trọng số", str(ROOT / "models/best.pt"))
tile = st.sidebar.number_input("Tiling (px, 0 = tắt)", 0, 4000, 0, 160,
                               help="Cắt ảnh lớn thành ô để bắt linh kiện nhỏ")
st.sidebar.markdown("**Ghép & phân loại lỗi**")
conf_thr = st.sidebar.slider("Ngưỡng conf 'chắc chắn'", 0.10, 0.90, 0.35, 0.05)
tol_ratio = st.sidebar.slider("Dung sai vị trí (× đường chéo linh kiện)", 0.1, 1.5, 0.5, 0.05)
gate_ratio = st.sidebar.slider("Bán kính tìm ghép (× đường chéo)", 1.0, 4.0, 2.0, 0.25)
use_h = st.sidebar.checkbox("Căn chỉnh Homography", True)
det_aligned = st.sidebar.checkbox("Chạy YOLO trên ảnh đã căn chỉnh", True,
                                  help="Nên bật: model nhận diện kém khi bo xoay chéo 30-60 độ")
reg_method = st.sidebar.selectbox("Thuật toán đặc trưng", ["sift", "orb", "advanced"])
recheck = st.sidebar.checkbox("Kiểm tra lại vùng nghi lỗi (chậm hơn)", False,
                              disabled=mode.startswith("Demo"))
_default_ref = ROOT / "real_board/pcb_reference.json"
if not _default_ref.exists():
    _default_ref = SAMPLES / "pcb_reference.json"
ref_json = st.sidebar.text_input("File cấu hình PCB chuẩn", str(_default_ref))
params = MatchParams(conf_thr=conf_thr, tol_ratio=tol_ratio, gate_ratio=gate_ratio)

tab_inspect, tab_ref, tab_eval = st.tabs(["🔍 Kiểm tra PCB", "🧩 Tạo cấu hình chuẩn", "📊 Kết quả đánh giá"])

# ------------------------------------------------------------------ tab kiểm tra
with tab_inspect:
    if not Path(ref_json).exists():
        st.error(f"Không thấy file cấu hình: {ref_json}. Tạo ở tab 'Tạo cấu hình chuẩn' hoặc chạy tools/make_samples.py")
        st.stop()
    demo = mode.startswith("Demo")
    img, dets_override = None, None
    if demo:
        cases = sorted(p.stem for p in SAMPLES.glob("*.jpg") if p.stem != "reference" and (SAMPLES / f"{p.stem}.detections.json").exists())
        if not cases:
            st.warning("Chưa có mẫu. Chạy: python tools/make_samples.py"); st.stop()
        case = st.selectbox("Chọn ca kiểm thử mẫu", cases)
        img = cv2.imread(str(SAMPLES / f"{case}.jpg"))
        from src.detection.json_detector import load_detections
        dets_override = load_detections(SAMPLES / f"{case}.detections.json")
        gt = json.loads((SAMPLES / "ground_truth.json").read_text()).get(case, {})
        st.caption(f"Lỗi đã chèn (đáp án): **{gt.get('injected_defect') or 'không có – bo đạt'}**  ·  "
                   "Detection là mô phỏng, không phải kết quả của model.")
    else:
        up = st.file_uploader("Tải ảnh PCB cần kiểm tra", type=["jpg", "jpeg", "png", "bmp"])
        cam = st.camera_input("…hoặc chụp bằng camera") if st.toggle("Dùng camera") else None
        f = up or cam
        if f is not None:
            img = read_upload(f)

    if img is not None:
        det = None if demo else get_detector(weights, int(tile))
        try:
            ins = Inspector.from_files(ref_json, det, params=params, registration_method=reg_method)
        except Exception as e:
            st.error(f"Lỗi nạp cấu hình chuẩn: {e}"); st.stop()
        for w in ins.ref.validate(CLASSES):
            st.warning(w)
        with st.spinner("Đang kiểm tra..."):
            out = ins.inspect(img, use_homography=use_h, detections=dets_override, recheck=recheck and not demo,
                              detect_on_aligned=det_aligned)
        res = out.result
        badge = {"PASS": ("✅ ĐẠT", "success"), "FAIL": ("❌ LỖI", "error"), "REVIEW": ("❓ CẦN KIỂM TRA LẠI", "warning")}[res.verdict]
        getattr(st, badge[1])(f"**Trạng thái PCB: {badge[0]}**   " +
                              "  ·  ".join(f"{STATUS_ICON[k]} {k}: {v}" for k, v in res.summary().items() if v and k != "PASS"))
        if out.warning:
            st.warning(out.warning)
        if out.registration is not None:
            r = out.registration
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Căn chỉnh", "OK" if r.ok else "THẤT BẠI")
            c2.metric("Inliers", r.n_inliers)
            c3.metric("Tỉ lệ inlier", f"{r.inlier_ratio:.0%}")
            c4.metric("Sai số tái chiếu (px)", "-" if np.isnan(r.reproj_rmse) else f"{r.reproj_rmse:.2f}")

        a, b = st.columns(2)
        a.image(to_rgb(out.annotated), caption="Ảnh gốc + kết quả", width="stretch")
        b.image(to_rgb(out.reference_view), caption="Sau căn chỉnh (hệ tọa độ PCB chuẩn)", width="stretch")

        st.subheader("Danh sách lỗi / chi tiết")
        rows = [f.to_row() for f in res.findings]
        df = pd.DataFrame(rows)
        show_ok = st.checkbox("Hiện cả vị trí PASS", False)
        view = df if show_ok else df[df.status != "PASS"]
        st.dataframe(view, width="stretch", hide_index=True)
        st.subheader("Đếm linh kiện theo loại")
        ct = pd.DataFrame(res.count_table())
        st.dataframe(ct, width="stretch", hide_index=True)
        d1, d2 = st.columns(2)
        d1.download_button("Tải findings (CSV)", df.to_csv(index=False).encode("utf-8-sig"), "findings.csv")
        d2.download_button("Tải ảnh kết quả", cv2.imencode(".jpg", out.annotated)[1].tobytes(), "annotated.jpg")

# ------------------------------------------------------------------ tab tạo cấu hình
with tab_ref:
    st.markdown("Tải ảnh **một bo chuẩn (đã kiểm tra bằng mắt là đúng)**. Model sẽ đề xuất danh sách vị trí; "
                "bạn **phải đối chiếu và sửa** rồi lưu.")
    board_id = st.text_input("Mã bo (board_id)", "PCB_01")
    ref_conf = st.slider("Ngưỡng conf khi tạo cấu hình", 0.2, 0.9, 0.5, 0.05)
    rup = st.file_uploader("Ảnh PCB chuẩn", type=["jpg", "jpeg", "png"], key="refup")
    if rup is not None:
        rimg = read_upload(rup)
        if st.button("Phát hiện & tạo bản nháp"):
            det = get_detector(weights, int(tile))
            st.session_state["draft"] = (rimg, build_reference(rimg, det.detect(rimg), board_id, ref_conf))
    if "draft" in st.session_state:
        rimg, draft = st.session_state["draft"]
        _, prev_col = st.columns([1, 1])
        preview = rimg.copy()
        for c in draft.components:
            p1 = (int(c.x - c.w / 2), int(c.y - c.h / 2)); p2 = (int(c.x + c.w / 2), int(c.y + c.h / 2))
            cv2.rectangle(preview, p1, p2, (0, 200, 0), 2); cv2.putText(preview, c.id, p1, cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1)
        st.image(to_rgb(preview), width="stretch")
        table = pd.DataFrame([vars(c) for c in draft.components])
        edited = st.data_editor(table, num_rows="dynamic", width="stretch",
                                column_config={"type": st.column_config.SelectboxColumn(options=CLASSES)})
        out_dir = st.text_input("Thư mục lưu", str(ROOT / "configs" / board_id))
        if st.button("Lưu cấu hình"):
            comps = [Component(**{k: (None if pd.isna(v) else v) for k, v in r.items()})
                     for r in edited.to_dict("records")]
            draft.components = comps
            warns = draft.validate(CLASSES)
            path = save_reference(draft, rimg, out_dir)
            st.success(f"Đã lưu {path}. Nhập đường dẫn này vào ô 'File cấu hình PCB chuẩn' ở thanh bên.")
            for w in warns:
                st.warning(w)

# ------------------------------------------------------------------ tab đánh giá
with tab_eval:
    st.caption("Kết quả từ evaluation/*.py trên bo MÔ PHỎNG. Chạy lại để cập nhật. Đây không phải hiệu năng trên PCB thật.")
    tdir = ROOT / "results/tables"
    for name, title in [("registration_summary", "Sai số căn chỉnh (px)"), ("inspection_summary", "Kiểm tra lỗi toàn luồng"),
                        ("inspection_per_defect_typical", "P/R/F1 theo loại lỗi"), ("inspection_tolerance_sweep", "Quét dung sai vị trí")]:
        p = tdir / f"{name}.csv"
        if p.exists():
            st.subheader(title); st.dataframe(pd.read_csv(p), width="stretch", hide_index=True)
    for fig in sorted((ROOT / "results/figures").glob("*.png")):
        st.image(str(fig), width="stretch")
