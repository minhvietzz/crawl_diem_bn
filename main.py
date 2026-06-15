import PIL.Image
import aiohttp
import asyncio
import base64
import PIL
import os
import json
import traceback
import pandas as pd
import random
import re
from fake_useragent import UserAgent
from bs4 import BeautifulSoup
from io import BytesIO
import sys
import io

# Optional imports for OCR fallback
_OCR_AVAILABLE = True
try:
    import pytesseract
    import cv2
    import numpy as np
    from playwright.async_api import async_playwright
except ImportError:
    _OCR_AVAILABLE = False
    pytesseract = None
    cv2 = None
    np = None
    async_playwright = None

# We still need numpy for coordinate manipulations, but it's required by pandas too, so it should be available.
if np is None:
    try:
        import numpy as np
    except ImportError:
        pass

# Đảm bảo terminal Windows hỗ trợ hiển thị tiếng Việt UTF-8 không bị lỗi UnicodeEncodeError và đẩy log thời gian thực
if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', line_buffering=True)

# Đảm bảo thư mục input và output tồn tại
os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# ========== KIỂM TRA VÀ CÀI ĐẶT ĐƯỜNG DẪN TESSERACT ==========
if _OCR_AVAILABLE and pytesseract:
    common_paths = [
        r'C:\Program Files\Tesseract-OCR\tesseract.exe',
        r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
        r'C:\Users\{}\AppData\Local\Tesseract-OCR\tesseract.exe'.format(os.getlogin() if sys.platform.startswith('win') else 'user'),
        '/usr/bin/tesseract',  # Linux
        '/usr/local/bin/tesseract'  # MacOS
    ]

    for path in common_paths:
        if os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            break

    try:
        pytesseract.get_tesseract_version()
        print("Đã tìm thấy Tesseract OCR")
    except Exception:
        _OCR_AVAILABLE = False
        print("\n" + "="*60)
        print("KHÔNG TÌM THẤY TESSERACT OCR HOẶC THIẾT LẬP SAI!")
        print("Vẫn tiếp tục chạy nếu đã có từ điển Captcha từ trước.")
        print("Nếu chưa có hoặc từ điển bị thiếu ký tự, script sẽ lỗi khi phải giải OCR.")
        print("="*60)
else:
    _OCR_AVAILABLE = False
    print("\n" + "="*60)
    print("OCR CHƯA ĐƯỢC CÀI ĐẶT (Thiếu pytesseract, opencv-python hoặc playwright).")
    print("Vẫn tiếp tục chạy nếu đã có từ điển Captcha từ trước.")
    print("Nếu chưa có hoặc từ điển bị thiếu ký tự, script sẽ báo lỗi khi cần giải OCR.")
    print("="*60)

ua = UserAgent()
RESULTS = []

# Playwright browser instance
_PW_INSTANCE = None
_PW_BROWSER = None
_PW_LOCK = asyncio.Lock()  # Lock cho việc tạo tab hoặc chụp screenshot nếu cần

# ========== CẤU HÌNH VÀ HÀM PHÂN TÍCH VECTOR CAPTCHA ==========
_DICT_FILE = "captcha_dict.json"
_CAPTCHA_DICT = {}
_DICT_LOCK = asyncio.Lock()

def load_captcha_dict():
    global _CAPTCHA_DICT
    if os.path.exists(_DICT_FILE):
        try:
            with open(_DICT_FILE, "r", encoding="utf-8") as f:
                _CAPTCHA_DICT = json.load(f)
            print(f"[i] Đã tải từ điển Captcha: {len(_CAPTCHA_DICT)} ký tự")
        except Exception as e:
            print(f"[-] Lỗi tải từ điển Captcha: {e}")
            _CAPTCHA_DICT = {}
    else:
        _CAPTCHA_DICT = {}

def save_captcha_dict():
    try:
        with open(_DICT_FILE, "w", encoding="utf-8") as f:
            json.dump(_CAPTCHA_DICT, f, indent=4)
    except Exception as e:
        print(f"[-] Lỗi lưu từ điển Captcha: {e}")

def get_normalized_coordinates(path_d: str):
    # Trích xuất toàn bộ số (tọa độ) từ thuộc tính d
    numbers = [float(n) for n in re.findall(r'[-+]?\d*\.\d+|\d+', path_d)]
    if not numbers:
        return None
    # Chuẩn hóa tọa độ tịnh tiến
    x_coords = numbers[0::2]
    y_coords = numbers[1::2]
    x_min, y_min = min(x_coords), min(y_coords)
    # Trả về flat list coordinates đã chuẩn hóa [x1-xmin, y1-ymin, x2-xmin, y2-ymin, ...]
    normalized = []
    for x, y in zip(x_coords, y_coords):
        normalized.extend([round(x - x_min, 4), round(y - y_min, 4)])
    return normalized

async def solve_captcha_vector(svg_content: str) -> tuple[str, bool]:
    """
    Cố gắng giải Captcha bằng phương pháp so khớp hình học Vector.
    Trả về (solved_text, used_ocr)
    - solved_text: chuỗi ký tự giải được (hoặc rỗng nếu thất bại)
    - used_ocr: True nếu phải dùng OCR dự phòng, False nếu dùng khớp vector thành công
    """
    try:
        soup = BeautifulSoup(svg_content, "xml")
        char_paths = []
        
        # 1. Lọc bỏ nhiễu và gom các nét chữ hợp lệ
        for path in soup.find_all("path"):
            fill = path.get("fill")
            if fill and fill != "none":
                char_paths.append(path)
                
        if len(char_paths) != 6:
            # Captcha của trang này luôn có đúng 6 ký tự
            return "", True
            
        # 2. Sắp xếp các ký tự từ trái qua phải theo x_min để có đúng thứ tự đọc
        def get_x_min(path):
            d = path.get("d", "")
            numbers = [float(n) for n in re.findall(r'[-+]?\d*\.\d+|\d+', d)]
            return min(numbers[0::2]) if numbers else 999
            
        char_paths.sort(key=get_x_min)
        
        # 3. Trích xuất vector tọa độ cho từng ký tự
        normalized_list = []
        for p in char_paths:
            coords = get_normalized_coordinates(p.get("d", ""))
            if not coords:
                return "", True
            normalized_list.append(coords)
            
        # 4. So khớp từng ký tự với từ điển
        solved_chars = []
        async with _DICT_LOCK:
            for coords in normalized_list:
                matched_char = None
                best_mae = 999.0
                n_points = len(coords)
                
                # Duyệt qua từng ký tự trong từ điển
                for char_val, templates in _CAPTCHA_DICT.items():
                    for t in templates:
                        # Chỉ so khớp nếu cùng số lượng điểm neo (độ dài tọa độ)
                        if len(t) == n_points:
                            mae = sum(abs(a - b) for a, b in zip(coords, t)) / n_points
                            if mae < 0.3 and mae < best_mae:
                                best_mae = mae
                                matched_char = char_val
                                
                if matched_char:
                    solved_chars.append(matched_char)
                else:
                    # Có ít nhất 1 ký tự không khớp trong từ điển -> Phải dùng OCR dự phòng
                    return "", True
                    
        return "".join(solved_chars), False
    except Exception as e:
        print(f"[!] Lỗi khi giải bằng Vector: {e}")
        return "", True

async def learn_new_characters(svg_content: str, solved_text: str):
    """
    Học thêm nét chữ mới từ kết quả giải đúng của OCR.
    """
    if not solved_text or len(solved_text) != 6:
        return
        
    try:
        soup = BeautifulSoup(svg_content, "xml")
        char_paths = []
        
        for path in soup.find_all("path"):
            fill = path.get("fill")
            if fill and fill != "none":
                char_paths.append(path)
                
        if len(char_paths) != 6:
            return
            
        def get_x_min(path):
            d = path.get("d", "")
            numbers = [float(n) for n in re.findall(r'[-+]?\d*\.\d+|\d+', d)]
            return min(numbers[0::2]) if numbers else 999
            
        char_paths.sort(key=get_x_min)
        
        async with _DICT_LOCK:
            changed = False
            for idx, p in enumerate(char_paths):
                char_val = solved_text[idx]
                coords = get_normalized_coordinates(p.get("d", ""))
                if not coords:
                    continue
                    
                # Kiểm tra xem ký tự này đã có nét tương tự trong từ điển chưa
                if char_val not in _CAPTCHA_DICT:
                    _CAPTCHA_DICT[char_val] = []
                    
                # So khớp xem nét này đã tồn tại chưa
                is_existing = False
                n_points = len(coords)
                for t in _CAPTCHA_DICT[char_val]:
                    if len(t) == n_points:
                        mae = sum(abs(a - b) for a, b in zip(coords, t)) / n_points
                        if mae < 0.3:
                            is_existing = True
                            break
                            
                if not is_existing:
                    _CAPTCHA_DICT[char_val].append(coords)
                    changed = True
                    print(f"[+] Học nét chữ mới: '{char_val}' ({n_points} điểm)")
                    
            if changed:
                save_captcha_dict()
    except Exception as e:
        print(f"[-] Lỗi trong quá trình học ký tự mới: {e}")

async def get_pw_browser():
    global _PW_INSTANCE, _PW_BROWSER
    if not _OCR_AVAILABLE:
        return None
    if _PW_BROWSER is None:
        _PW_INSTANCE = await async_playwright().start()
        _PW_BROWSER = await _PW_INSTANCE.chromium.launch()
        print("[i] Đã khởi động Playwright Chromium browser")
    return _PW_BROWSER

async def close_pw_browser():
    global _PW_INSTANCE, _PW_BROWSER
    try:
        if _PW_BROWSER:
            await _PW_BROWSER.close()
    except Exception as e:
        print(f"[i] Không thể đóng browser sạch sẽ (có thể đã tự đóng trước đó): {e}")
    finally:
        _PW_BROWSER = None
        
    try:
        if _PW_INSTANCE:
            await _PW_INSTANCE.stop()
    except Exception as e:
        pass
    finally:
        _PW_INSTANCE = None


async def solve_captcha_svg(browser, svg_content: str) -> str:
    """Dùng BeautifulSoup để loại bỏ nét nhiễu và thêm viền (stroke=0.5) cho ký tự.
    Sau đó render bằng Playwright, phóng to 6x nội suy CUBIC và giải OCR bằng Tesseract."""
    if not _OCR_AVAILABLE or browser is None:
        print("[-] Cần giải Captcha bằng OCR nhưng bộ giải OCR (Tesseract/Playwright) chưa được thiết lập!")
        return ""
    try:
        # 1. Clean SVG và thêm stroke
        soup = BeautifulSoup(svg_content, "xml")
        
        # Đổi hình nền thành trắng tinh #ffffff
        rect = soup.find("rect")
        if rect:
            rect["fill"] = "#ffffff"
            
        for path in soup.find_all("path"):
            fill = path.get("fill")
            stroke = path.get("stroke")
            
            # Loại bỏ nét nhiễu: có stroke và fill="none" (hoặc không có fill)
            if stroke and (not fill or fill == "none"):
                path.decompose()
            elif fill and fill != "none":
                # Ký tự: thêm viền trùng màu fill để lấp đầy phần rỗng bên trong nét chữ
                path["stroke"] = fill
                path["stroke-width"] = "0.5"
                path["stroke-linejoin"] = "round"
                path["stroke-linecap"] = "round"
                
        cleaned_svg = str(soup)

        html = f"""<!DOCTYPE html>
<html><body style="margin:0;padding:0;background:white;">
{cleaned_svg}
</body></html>"""
        
        async with _PW_LOCK:
            page = await browser.new_page(viewport={"width": 180, "height": 60})
            await page.set_content(html)
            img_bytes = await page.screenshot(
                clip={"x": 0, "y": 0, "width": 180, "height": 60},
                scale="css"
            )
            await page.close()

        # Chuyển sang numpy array màu xám
        img_rgb = np.array(PIL.Image.open(BytesIO(img_bytes)).convert("RGB"))
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

        # Cắt ảnh sát biên chữ để giảm khoảng trắng thừa
        y_indices, x_indices = np.where(gray < 250)
        if len(x_indices) == 0 or len(y_indices) == 0:
            crop = gray
        else:
            x_min, x_max = np.min(x_indices), np.max(x_indices)
            y_min, y_max = np.min(y_indices), np.max(y_indices)
            pad = 12
            crop_h = y_max - y_min + 1
            crop_w = x_max - x_min + 1
            crop = np.ones((crop_h + 2 * pad, crop_w + 2 * pad), dtype=np.uint8) * 255
            crop[pad:pad+crop_h, pad:pad+crop_w] = gray[y_min:y_max+1, x_min:x_max+1]

        # Phóng to 6x bằng CUBIC interpolation để nét chữ mượt mà
        big = cv2.resize(crop, (crop.shape[1] * 6, crop.shape[0] * 6), interpolation=cv2.INTER_CUBIC)
        
        # Ngưỡng hóa nhị phân tại 240 (chữ đen trên nền trắng)
        _, thresh = cv2.threshold(big, 240, 255, cv2.THRESH_BINARY)

        text = pytesseract.image_to_string(
            PIL.Image.fromarray(thresh),
            config="--oem 1 --psm 7 -c tessedit_char_whitelist=abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890"
        ).strip()
        
        # Làm sạch khoảng trắng và đưa về chữ thường
        text = "".join(text.split()).lower()
        return text
    except Exception as e:
        print(f"Lỗi giải captcha (playwright): {str(e)}")
        return ""


def or_zero(a) -> float:
    try:
        if a is None or a == "":
            return 0.0
        return float(a)
    except:
        return 0.0


class ScraperWorker:
    def __init__(self, worker_id: int, browser, queue: asyncio.Queue, on_success_callback):
        self.worker_id = worker_id
        self.browser = browser
        self.queue = queue
        self.on_success = on_success_callback
        self.session = None
        self.captcha_id = ""
        self.captcha_val = ""
        self.used_ocr = False
        self.last_svg_image = ""

    async def run(self):
        self.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=1)
        )
        try:
            await self.refresh_captcha()
            while True:
                sbd = await self.queue.get()
                try:
                    result = await self.lookup(sbd)
                    self.on_success(sbd, result)
                except Exception as e:
                    print(f"Worker {self.worker_id} - Lỗi khi xử lý SBD {sbd}: {e}")
                finally:
                    self.queue.task_done()
        except asyncio.CancelledError:
            pass
        finally:
            await self.session.close()

    async def set_captcha(self, uuid: str, image_svg: str):
        self.captcha_id = uuid
        self.last_svg_image = image_svg
        
        # 1. Cố gắng giải bằng Vector trước
        val, used_ocr = await solve_captcha_vector(image_svg)
        if not used_ocr:
            self.captcha_val = val
            self.used_ocr = False
        else:
            # 2. Dự phòng bằng OCR nếu có sẵn
            if not _OCR_AVAILABLE:
                print(f"Worker {self.worker_id} - [-] Không có bộ giải OCR dự phòng (Tesseract/Playwright). Thử khớp Vector tốt nhất...")
                self.captcha_val = val
                self.used_ocr = True
            else:
                browser = await get_pw_browser()
                self.captcha_val = await solve_captcha_svg(browser, image_svg)
                self.used_ocr = True

    async def refresh_captcha(self):
        try:
            async with self.session.get(
                "https://diemthi10.bacninh.edu.vn/api/captcha",
                headers={"User-Agent": ua.random}
            ) as r:
                payload = await r.json()
                if payload.get("errorCode") == 0 and payload.get("data"):
                    captcha_data = payload["data"]
                    await self.set_captcha(captcha_data["uuid"], captcha_data["image"])
                else:
                    print(f"Worker {self.worker_id} - [-] Lỗi refresh_captcha: {payload.get('message', 'Không rõ')}")
        except Exception as e:
            print(f"Worker {self.worker_id} - [-] Lỗi refresh_captcha: {str(e)}")
            self.captcha_id = "error"
            self.captcha_val = ""
            self.used_ocr = False
            self.last_svg_image = ""

    async def lookup(self, sbd: str) -> dict:
        tries = 0
        while tries < 15:
            try:
                async with self.session.post(
                    url="https://diemthi10.bacninh.edu.vn/api/lookup",
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                        "User-Agent": ua.random,
                    },
                    json={
                        "uuid": self.captcha_id,
                        "captcha": self.captcha_val,
                        "sbd": sbd,
                    },
                    ssl=False
                ) as r:
                    status = r.status
                    payload = await r.json()
                    
                    diemthi = payload.get("data", {}).get("diemthi") if payload.get("data") else None
                    captcha_new = payload.get("data", {}).get("captcha") if payload.get("data") else None
                    
                    if status == 200 and payload.get("errorCode") == 0 and diemthi:
                        # Nếu thành công bằng OCR, lưu nét chữ mới học được
                        if self.used_ocr and self.captcha_val:
                            await learn_new_characters(self.last_svg_image, self.captcha_val)

                        if captcha_new and captcha_new.get("uuid") and captcha_new.get("image"):
                            await self.set_captcha(captcha_new["uuid"], captcha_new["image"])
                        else:
                            await self.refresh_captcha()
                            
                        return {
                            "SBD": sbd,
                            "Họ và tên": diemthi.get("FULLNAME", ""),
                            "Giới tính": diemthi.get("GIOIT", ""),
                            "Ngày sinh": diemthi.get("BIRTHDATE", ""),
                            "Trường ĐKDT": diemthi.get("TENTRUONG", ""),
                            "Ngữ văn": or_zero(diemthi.get("NGUVAN", 0)),
                            "Tiếng Anh": or_zero(diemthi.get("TIENGANH", 0)),
                            "Toán Trắc Nghiệm": or_zero(diemthi.get("TOANTRN", 0)),
                            "Toán Tự Luận": or_zero(diemthi.get("TOANTULUAN", 0)),
                            "Tổng toán": or_zero(diemthi.get("TONGTOAN", 0)),
                            "Điểm ưu tiên": or_zero(diemthi.get("DIEMUT", 0)),
                            "Điểm khuyến khích": or_zero(diemthi.get("DIEMKK", 0)),
                            "Tổng đại trà": or_zero(diemthi.get("TONGDT", 0)),
                            "Môn chuyên": diemthi.get("MONCHUYEN", "") or "",
                            "Điểm chuyên": or_zero(diemthi.get("DIEMCHUYEN", 0))
                        }
                    
                    msg = payload.get("message", "Lỗi không xác định")
                    
                    # Nếu giải đúng captcha nhưng SBD không tồn tại (cũng xem là thành công captcha)
                    if "không tìm thấy" in msg.lower() or "không tồn tại" in msg.lower():
                        if self.used_ocr and self.captcha_val:
                            await learn_new_characters(self.last_svg_image, self.captcha_val)

                        if captcha_new and captcha_new.get("uuid") and captcha_new.get("image"):
                            await self.set_captcha(captcha_new["uuid"], captcha_new["image"])
                        else:
                            await self.refresh_captcha()
                            
                        return {
                            "SBD": sbd,
                            "Họ và tên": "KHÔNG TÌM THẤY",
                            "Giới tính": "",
                            "Ngày sinh": "",
                            "Trường ĐKDT": "",
                            "Ngữ văn": 0.0,
                            "Tiếng Anh": 0.0,
                            "Toán Trắc Nghiệm": 0.0,
                            "Toán Tự Luận": 0.0,
                            "Tổng toán": 0.0,
                            "Điểm ưu tiên": 0.0,
                            "Điểm khuyến khích": 0.0,
                            "Tổng đại trà": 0.0,
                            "Môn chuyên": "",
                            "Điểm chuyên": 0.0
                        }

                    # Nếu sai captcha hoặc lỗi khác, lấy captcha mới và thử lại
                    if captcha_new and captcha_new.get("uuid") and captcha_new.get("image"):
                        await self.set_captcha(captcha_new["uuid"], captcha_new["image"])
                    else:
                        await self.refresh_captcha()
                    
                    tries += 1
                    await asyncio.sleep(0.2)
                    
            except Exception as e:
                await self.refresh_captcha()
                tries += 1
                await asyncio.sleep(0.5)
                
        return {
            "SBD": sbd,
            "Họ và tên": "THẤT BẠI",
            "Giới tính": "",
            "Ngày sinh": "",
            "Trường ĐKDT": "",
            "Ngữ văn": 0.0,
            "Tiếng Anh": 0.0,
            "Toán Trắc Nghiệm": 0.0,
            "Toán Tự Luận": 0.0,
            "Tổng toán": 0.0,
            "Điểm ưu tiên": 0.0,
            "Điểm khuyến khích": 0.0,
            "Tổng đại trà": 0.0,
            "Môn chuyên": "",
            "Điểm chuyên": 0.0
        }


async def main():
    global RESULTS
    
    # Tải từ điển Captcha đã lưu
    load_captcha_dict()
    
    # Đảm bảo thư mục input và output tồn tại
    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    
    # Tìm toàn bộ file .xlsx trong thư mục input
    input_files = [f for f in os.listdir("input") if f.endswith(".xlsx")]
    
    if not input_files:
        print("\n" + "="*60)
        print("THƯ MỤC 'input' TRỐNG HOẶC KHÔNG CÓ FILE .xlsx!")
        print("Vui lòng copy các file .xlsx chứa SBD vào thư mục 'input' rồi chạy lại.")
        print("Cấu trúc cột trong file Excel đầu vào cần có cột: SBD")
        print("="*60)
        return
        
    print(f"Tìm thấy {len(input_files)} file đầu vào trong thư mục 'input': {input_files}")
    
    try:
        browser = None
        
        for file_name in input_files:
            input_path = os.path.join("input", file_name)
            output_path = os.path.join("output", file_name)
            print(f"\n==========================================")
            print(f"Đang xử lý file: {file_name}")
            print(f"==========================================")
            
            # Đọc file xlsx
            try:
                df_inp = pd.read_excel(input_path, dtype=str)
                sbd_col = None
                for col in df_inp.columns:
                    if str(col).strip().upper() == "SBD":
                        sbd_col = col
                        break
                if sbd_col is None:
                    print(f"[-] Lỗi: File '{file_name}' không chứa cột 'SBD' hoặc 'sbd'. Bỏ qua file này.")
                    continue
                
                # Lấy danh sách SBD
                sbd_list = df_inp[sbd_col].dropna().astype(str).str.strip().tolist()
                sbd_list = [s for s in sbd_list if s]
            except Exception as e:
                print(f"[-] Lỗi khi đọc file '{file_name}': {str(e)}. Bỏ qua file này.")
                continue
                
            total = len(sbd_list)
            if total == 0:
                print(f"[-] File '{file_name}' không chứa bất kỳ SBD hợp lệ nào. Bỏ qua.")
                continue
                
            print(f"Tìm thấy {total} số báo danh cần tra cứu.")
            
            # Reset biến RESULTS cho mỗi file đầu vào mới
            RESULTS = []
            
            queue = asyncio.Queue()
            for sbd in sbd_list:
                queue.put_nowait(sbd)

            counter = 0
            def on_success(sbd, result):
                nonlocal counter
                RESULTS.append(result)
                counter += 1
                
                fullname = result.get("Họ và tên", "")
                if fullname == "KHÔNG TÌM THẤY":
                    print(f"  [!] [{counter}/{total}] SBD {sbd} -> KHÔNG TÌM THẤY (Không tồn tại hoặc không hợp hệ)")
                elif fullname == "THẤT BẠI":
                    print(f"  [x] [{counter}/{total}] SBD {sbd} -> THẤT BẠI (Lỗi kết nối/Captcha quá 15 lần)")
                else:
                    nguvan = result.get("Ngữ văn", 0.0)
                    tienganh = result.get("Tiếng Anh", 0.0)
                    tongtoan = result.get("Tổng toán", 0.0)
                    print(f"  [+] [{counter}/{total}] SBD {sbd} -> THÀNH CÔNG: {fullname} (Văn: {nguvan} | Anh: {tienganh} | Toán: {tongtoan})")

                # Lưu tạm kết quả sau mỗi 5 SBDs
                if counter % 5 == 0 or counter == total:
                    df_temp = pd.DataFrame(RESULTS)
                    df_temp.to_excel(output_path, index=False)

            # Khởi tạo 3 worker song song
            num_workers = 3
            workers = [ScraperWorker(i, browser, queue, on_success) for i in range(num_workers)]
            worker_tasks = [asyncio.create_task(w.run()) for w in workers]

            # Chờ queue xử lý xong
            await queue.join()

            # Hủy các workers
            for task in worker_tasks:
                task.cancel()
            await asyncio.gather(*worker_tasks, return_exceptions=True)
            
            # Lưu và sắp xếp kết quả cuối cùng cho file này
            df_final = pd.DataFrame(RESULTS)
            df_final = df_final.sort_values(by="SBD")
            df_final.to_excel(output_path, index=False)
            print(f"[+] Hoàn thành file '{file_name}'! Kết quả đã lưu vào '{output_path}'.")
            
        print("\n[+] ĐÃ HOÀN THÀNH TẤT CẢ CÁC FILE!")
    finally:
        await close_pw_browser()


if __name__ == "__main__":
    asyncio.run(main())