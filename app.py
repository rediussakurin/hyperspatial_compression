"""
高光谱图像压缩工具 - Flask 后端
支持 .mat (v5/v7/v7.3) 格式，提供降维压缩 API。
默认端口 5001。
"""
import os
import io
import uuid
import base64
import numpy as np
import scipy.io
import h5py
from PIL import Image
from flask import Flask, request, jsonify, render_template, send_file

from compression import compress

app = Flask(__name__)
app.secret_key = os.urandom(24).hex()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

# 内存存储
data_store = {}   # file_id -> {data, wavelengths, has_wavelengths, shape, filename}


def _flush_old_uploads(keep=10):
    """清理旧上传，保留最近 keep 个。"""
    try:
        mat_files = sorted(
            [f for f in os.listdir(UPLOAD_DIR) if f.endswith('.mat')],
            key=lambda f: os.path.getmtime(os.path.join(UPLOAD_DIR, f)),
        )
        for old in mat_files[:-keep]:
            os.remove(os.path.join(UPLOAD_DIR, old))
    except Exception:
        pass


def load_mat(filepath):
    """加载 .mat 文件，返回 (bands, H, W) 排列的 3D numpy 数组。"""
    try:
        with h5py.File(filepath, 'r') as f:
            for key in f.keys():
                obj = f[key]
                if isinstance(obj, h5py.Dataset) and len(obj.shape) == 3:
                    return np.array(obj, dtype=np.float64)
    except (OSError, NotImplementedError):
        pass

    try:
        mat = scipy.io.loadmat(filepath)
        for key, val in mat.items():
            if key.startswith('__'):
                continue
            arr = np.array(val, dtype=np.float64)
            if arr.ndim == 3:
                return np.transpose(arr, (2, 0, 1))
    except Exception:
        pass

    raise ValueError("无法在 .mat 文件中找到 3D 高光谱数据")


def find_wavelength_file(seed_path):
    """在附近目录查找波长文件，返回 1D 数组或 None。"""
    dirs_to_search = [os.path.dirname(os.path.abspath(seed_path)), UPLOAD_DIR]
    for d in dirs_to_search:
        for fname in ['wavelength_corrected.txt', 'wavelengths.txt']:
            wl_path = os.path.join(d, fname)
            if os.path.exists(wl_path):
                try:
                    wl = np.genfromtxt(wl_path, dtype=np.float64).flatten()
                    if len(wl) > 0:
                        return wl
                except Exception:
                    pass
    return None


def normalize_band(band_2d):
    """单频段 min-max 归一化到 0-255。"""
    bmin, bmax = band_2d.min(), band_2d.max()
    if abs(bmax - bmin) < 1e-12:
        return np.zeros_like(band_2d, dtype=np.uint8)
    return ((band_2d - bmin) / (bmax - bmin) * 255).astype(np.uint8)


# ═══════════════════════════════════════════════════════════════
#  API 端点
# ═══════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    """上传 .mat 文件（+ 可选波长文件），返回元数据。"""
    if 'file' not in request.files:
        return jsonify({'error': '未接收到文件'}), 400

    file = request.files['file']
    fname = file.filename
    if not fname:
        return jsonify({'error': '文件名为空'}), 400

    _flush_old_uploads()
    safe_name = os.path.basename(fname)
    mat_path = os.path.join(UPLOAD_DIR, safe_name)
    file.save(mat_path)

    try:
        data = load_mat(mat_path)
        bands, height, width = data.shape

        wavelengths = find_wavelength_file(mat_path)

        wl_file = request.files.get('wl_file')
        if wl_file and wl_file.filename:
            wl_tmp = os.path.join(UPLOAD_DIR, 'wavelength_corrected.txt')
            wl_file.save(wl_tmp)
            try:
                wl = np.genfromtxt(wl_tmp, dtype=np.float64).flatten()
                if len(wl) == bands:
                    wavelengths = wl
            except Exception:
                pass

        has_wl = wavelengths is not None and len(wavelengths) == bands
        wl_final: np.ndarray = wavelengths if has_wl else np.arange(1, bands + 1, dtype=np.float64)  # type: ignore[assignment]

        file_id = uuid.uuid4().hex
        data_store[file_id] = {
            'data': data,
            'wavelengths': wl_final,
            'has_wavelengths': has_wl,
            'shape': (int(bands), int(height), int(width)),
            'filename': safe_name,
        }

        wl_rounded = [round(float(w), 2) for w in wl_final]

        return jsonify({
            'file_id': file_id,
            'bands': bands,
            'height': height,
            'width': width,
            'wavelengths': wl_rounded,
            'has_wavelengths': has_wl,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/compress', methods=['POST'])
def compress_image():
    """执行降维压缩，返回压缩统计 + compressed_file_id。"""
    payload = request.get_json()
    file_id = payload.get('file_id')
    method = payload.get('method', 'band_selection')
    level = payload.get('level', 'standard')
    custom_n = payload.get('custom_n_components')
    custom_vt = payload.get('custom_variance_threshold')
    band_criterion = payload.get('band_criterion', 'variance')

    stored = data_store.get(file_id)
    if stored is None:
        return jsonify({'error': '文件会话已过期，请重新上传'}), 400

    data = stored['data']
    bands, height, width = data.shape

    try:
        result = compress(
            data, method=method, level=level,
            custom_n_components=int(custom_n) if custom_n is not None else None,
            custom_variance_threshold=float(custom_vt) if custom_vt is not None else None,
            band_criterion=band_criterion,
        )
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    comp_id = uuid.uuid4().hex
    data_store[comp_id] = {
        'data': result.compressed_data,
        'wavelengths': stored['wavelengths'],
        'has_wavelengths': stored['has_wavelengths'],
        'shape': (result.compressed_bands, height, width),
        'filename': f"compressed_{stored['filename']}",
        'result': result,
    }

    response = {
        'compressed_file_id': comp_id,
        'original_bands': result.original_bands,
        'compressed_bands': result.compressed_bands,
        'method': result.method,
        'params': result.params,
        'compression_ratio': round(result.compression_ratio, 2),
        'variance_retained': round(result.variance_retained, 6) if result.variance_retained else None,
    }
    if result.variance_ratios:
        response['variance_ratios'] = [round(v, 6) for v in result.variance_ratios]
    if result.eigenvalues:
        response['eigenvalues'] = [round(v, 4) for v in result.eigenvalues]
    if result.selected_indices:
        response['selected_indices'] = result.selected_indices
    if result.band_scores:
        response['band_scores'] = [round(v, 6) for v in result.band_scores]
    if result.singular_values:
        response['singular_values'] = [round(v, 4) for v in result.singular_values]

    return jsonify(response)


@app.route('/preview-rgb', methods=['POST'])
def preview_rgb():
    """合成原始 + 压缩后两张 RGB 伪彩色图像，返回 base64 PNG。"""
    payload = request.get_json()
    orig_id = payload.get('orig_file_id')
    comp_id = payload.get('comp_file_id')
    r_idx = int(payload['r'])
    g_idx = int(payload['g'])
    b_idx = int(payload['b'])

    orig = data_store.get(orig_id)
    comp = data_store.get(comp_id)
    if orig is None or comp is None:
        return jsonify({'error': '文件会话已过期，请重新上传'}), 400

    def _make_rgb(ds, idxs):
        chs = [normalize_band(ds[i]) for i in idxs]
        return np.stack(chs, axis=-1)

    try:
        orig_rgb = _make_rgb(orig['data'], [r_idx, g_idx, b_idx])
    except IndexError:
        return jsonify({'error': 'RGB 索引超出原始数据频段范围'}), 400

    # 压缩后的 RGB：波段选择直接取选中频段，PCA/SVD 取前三个主成分
    comp_data = comp['data']
    c_bands = comp_data.shape[0]
    if c_bands >= 3:
        try:
            comp_rgb = _make_rgb(comp_data, [r_idx, g_idx, b_idx]) if r_idx < c_bands else _make_rgb(comp_data, [0, min(1, c_bands-1), min(2, c_bands-1)])
        except IndexError:
            comp_rgb = _make_rgb(comp_data, [0, min(1, c_bands-1), min(2, c_bands-1)])
    else:
        # 不足3个成分时用同一成分做灰度图
        ch = normalize_band(comp_data[0])
        comp_rgb = np.stack([ch, ch, ch], axis=-1)

    def _b64(rgb_arr):
        img = Image.fromarray(rgb_arr, mode='RGB')
        buf = io.BytesIO()
        img.save(buf, format='PNG', optimize=True)
        buf.seek(0)
        return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

    return jsonify({
        'orig_image': _b64(orig_rgb),
        'comp_image': _b64(comp_rgb),
        'orig_shape': [orig['shape'][2], orig['shape'][1]],
        'comp_shape': [comp['shape'][2], comp['shape'][1]],
    })


@app.route('/preview-spectrum', methods=['POST'])
def preview_spectrum():
    """获取指定像素的原始 vs 压缩后光谱曲线数据。"""
    payload = request.get_json()
    orig_id = payload.get('file_id')
    comp_id = payload.get('comp_file_id')
    x = int(payload['x'])
    y = int(payload['y'])

    orig_stored = data_store.get(orig_id)
    comp_stored = data_store.get(comp_id)
    if orig_stored is None or comp_stored is None:
        return jsonify({'error': '文件会话已过期，请重新上传'}), 400

    orig_data = orig_stored['data']
    orig_wl = orig_stored['wavelengths']
    orig_bands, height, width = orig_data.shape

    if x < 0 or x >= width or y < 0 or y >= height:
        return jsonify({'error': f'像素坐标 ({x}, {y}) 超出图像范围 ({width}×{height})'}), 400

    orig_spec = np.array(orig_data[:, y, x], dtype=np.float64).tolist()

    comp_data = comp_stored['data']
    comp_result = comp_stored.get('result')
    comp_spec = np.array(comp_data[:, y, x], dtype=np.float64).tolist()

    result = {
        'x': x, 'y': y,
        'orig_wavelengths': [round(float(w), 4) for w in orig_wl],
        'orig_spectrum': [round(float(v), 6) for v in orig_spec],
        'comp_spectrum': [round(float(v), 6) for v in comp_spec],
    }

    # 如果是波段选择，压缩后保留的频段有对应波长
    if comp_result is not None and comp_result.selected_indices:
        result['comp_wavelengths'] = [round(float(orig_wl[i]), 4) for i in comp_result.selected_indices]
    else:
        result['comp_wavelengths'] = list(range(1, len(comp_spec) + 1))

    return jsonify(result)


@app.route('/download', methods=['POST'])
def download_compressed():
    """下载压缩后的 .mat 文件。"""
    payload = request.get_json()
    comp_id = payload.get('comp_file_id')

    comp = data_store.get(comp_id)
    if comp is None:
        return jsonify({'error': '文件会话已过期，请重新上传'}), 400

    comp_data = comp['data']
    filename = comp.get('filename', 'compressed.mat')

    # 保存为 MATLAB v5 格式（scipy.io.savemat）
    output_name = f"compressed_{comp_id[:8]}.mat"
    output_path = os.path.join(UPLOAD_DIR, output_name)

    # scipy.io.savemat: 按 (H, W, B) 存储
    scipy.io.savemat(
        output_path,
        {'compressed_data': np.transpose(comp_data, (1, 2, 0))},
        do_compression=True,
    )

    return send_file(output_path, as_attachment=True, download_name=output_name)


# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)
