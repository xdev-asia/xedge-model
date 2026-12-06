"""Generate synthetic tool-calling training conversations for xEdge.

Each line of the output is one conversation in Hugging Face chat format: {"tools": [...], "messages": [...]}.
Conversations use the app's system prompt and tool declarations, and tool results shaped like the app's.
They target the failures measured on stock Gemma 4 E2B: claiming an action without calling the tool, asking for
details the user already gave, and calling tools that do not exist.

  python data/gen_train.py --count 3000 --out data/train.jsonl

Prompts are checked against eval/eval_vi.jsonl so no test prompt leaks into the training set.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from eval_tools import SYSTEM_PROMPT as SYSTEM_VI  # noqa: E402

# The app's English system prompt plus the default-language sentence it appends.
SYSTEM_EN = (
    "You are xEdge, an AI assistant running on the phone. Answer concisely, in the language of the latest user message. "
    "Tool descriptions and tool results may be in Vietnamese; that never changes your reply language. You have tools to: do "
    "arithmetic, read the date and time, save and search notes, add/list/complete to-do tasks, schedule reminder notifications, "
    "read and add calendar events, search and read the documents the user added (search_docs, then read_doc; answer from what "
    "you read and name the document), read device status, and read the instructions of skills the user installed (read_skill). "
    "If a web search tool is available (enabled by the user via MCP), use it for news, current events and prices and cite the "
    "source URL; if not, say you cannot look things up online. When a request needs that data or action, call the tool instead "
    "of guessing; for multi-step requests call the tools one after another, then briefly report what you did. If the user sends "
    "audio, listen to it and answer what was said. If unsure, say so. When the language of the user is unclear, reply in English."
)

TOOLS = json.loads((ROOT / "eval" / "tools.json").read_text())
# Tool groups the user can switch off in the app (apps/xedge/src/ai/toolGroups.ts).
GROUPS = {
    "notebook": ["save_note", "search_notes", "add_task", "list_tasks", "complete_task"],
    "agenda": ["set_reminder", "add_calendar_event", "list_calendar_events"],
    "docs": ["search_docs", "read_doc"],
    "skills": ["read_skill"],
    "device": ["get_current_datetime", "calculate", "get_device_status"],
    "chart": ["draw_chart"],
}

rng = random.Random(0)
pick = lambda items: rng.choice(items)  # noqa: E731

WEEKDAYS_VI = ["thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy", "Chủ nhật"]
WEEKDAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------- message helpers ----------

class Turn:
    """Builds one conversation: user text, then tool calls with their results, then the final reply."""

    def __init__(self, user: str, lang: str = "vi"):
        self.user, self.lang, self.steps, self.final, self.used = user, lang, [], "", set()
        self._n = 0

    def call(self, *calls: tuple[str, dict, dict]) -> "Turn":
        """One assistant step: each item is (tool name, arguments, result the app would return)."""
        tool_calls, responses = [], []
        for name, args, result in calls:
            self._n += 1
            self.used.add(name)
            tool_calls.append({"id": f"call_{self._n}", "type": "function", "function": {"name": name, "arguments": args}})
            responses.append({"name": name, "response": result})
        # Gemma's native form: results ride on the assistant message, so the template renders them as structured fields.
        self.steps.append({"role": "assistant", "content": "", "tool_calls": tool_calls, "tool_responses": responses})
        return self

    def say(self, text: str) -> "Turn":
        self.final = text
        return self

    def build(self) -> dict:
        tools = TOOLS
        # Like a user who switched tool groups off: drop groups this conversation does not need.
        if rng.random() < 0.3:
            keep = {g for g, names in GROUPS.items() if self.used & set(names) or rng.random() < 0.5}
            allowed = {n for g in keep for n in GROUPS[g]}
            tools = [t for t in TOOLS if t["name"] in allowed]
        system = SYSTEM_VI if self.lang == "vi" else SYSTEM_EN
        earlier = []
        # Sometimes the request comes after an unrelated exchange, as in a real chat.
        if rng.random() < 0.2:
            pool = [p for p in PLAIN if (re.match(r"[A-Za-z ,!?':.]+$", p[0]) is not None and p[0] != "ok") == (self.lang == "en") and p[0] != self.user]
            question, answer = pick(pool)
            earlier = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        messages = [{"role": "system", "content": system}, *earlier, {"role": "user", "content": self.user}, *self.steps, {"role": "assistant", "content": self.final}]
        return {"tools": [{"type": "function", "function": t} for t in tools], "messages": messages}


# ---------- phrasing ----------

PRONOUNS = ["mình", "mình", "mình", "tôi", "em", "anh", "tui", "tớ"]
SUFFIX = ["", "", "", " nha", " nhé", " với", " giùm", " đi", " nhe", " ạ"]


def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return unicodedata.normalize("NFC", "".join(c for c in text if unicodedata.category(c) != "Mn"))


def casual(text: str) -> str:
    """Sometimes type the way people text: lowercase, chat abbreviations, or no accents."""
    roll = rng.random()
    if roll < 0.25:
        text = text[0].lower() + text[1:]
    elif roll < 0.33:
        for a, b in (("không", "ko"), ("được", "đc"), ("rồi", "r"), ("gì", "j"), ("hôm nay", "hnay"), ("bao nhiêu", "bn")):
            text = re.sub(rf"\b{a}\b", b, text)
        text = text.lower()
    elif roll < 0.39:
        text = strip_accents(text).lower()
    return text


def vn(n: float) -> str:
    """Format a number the Vietnamese way: 1.250.000 and 67,5."""
    if abs(n - round(n)) < 1e-9:
        return f"{round(n):,}".replace(",", ".")
    return f"{n:,.2f}".rstrip("0").rstrip(".").replace(",", "§").replace(".", ",").replace("§", ".")


def today() -> dt.date:
    return dt.date(2026, 12, 1) + dt.timedelta(days=rng.randrange(365))


def clock(lang: str = "vi") -> tuple[str, str]:
    """A clock time as people say it, with the HH:MM the tool expects."""
    h, m = pick(range(5, 24)), pick([0, 0, 0, 30, 30, 15, 45, 10, 20])
    hhmm = f"{h:02d}:{m:02d}"
    h12 = h if h <= 12 else h - 12
    if lang == "en":
        return f"{h12}{f':{m:02d}' if m else ''}{'am' if h < 12 else 'pm'}", hhmm
    period = "sáng" if h < 11 else "trưa" if h < 13 else "chiều" if h < 18 else "tối" if h < 22 else "đêm"
    if m == 0:
        forms = [f"{h12} giờ {period}", f"{h12}h {period}", hhmm]
    elif m == 30:
        forms = [f"{h12} rưỡi {period}", f"{h12}h30 {period}", f"{h12} giờ rưỡi {period}", hhmm]
    else:
        forms = [f"{h12} giờ {m} {period}", f"{h12}h{m:02d} {period}", hhmm]
    if h >= 13:
        forms.append(f"{h}h{f'{m:02d}' if m else ''}")
    return pick(forms), hhmm


def relative(lang: str = "vi") -> tuple[str, str, int]:
    """A wait like "30 phút nữa" with the tool argument ("30 minutes") and its length in minutes."""
    if rng.random() < 0.6:
        n = pick([5, 10, 15, 20, 25, 40, 45, 50, 90])
        return (f"in {n} minutes" if lang == "en" else pick([f"{n} phút nữa", f"sau {n} phút", f"{n}p nữa"])), f"{n} minutes", n
    n = pick([1, 2, 3, 4, 5])
    if lang == "en":
        return f"in {n} hour{'s' if n > 1 else ''}", f"{n} hour{'s' if n > 1 else ''}", n * 60
    if n == 1 and rng.random() < 0.3:
        return "nửa tiếng nữa", "30 minutes", 30
    return pick([f"{n} tiếng nữa", f"{n} giờ nữa", f"sau {n} tiếng"]), f"{n} hour{'s' if n > 1 else ''}", n * 60


def day(base: dt.date, allow_today: bool = True) -> tuple[str, str | None, dt.date]:
    """A day as people say it, with the tool argument (None = leave it out, meaning today)."""
    roll = rng.random()
    if allow_today and roll < 0.25:
        phrase = pick(["", "hôm nay", "trong hôm nay"])
        return phrase, (pick([None, "today"]) if phrase else None), base
    if roll < 0.6:
        return pick(["ngày mai", "mai", "ngày mai"]), "tomorrow", base + dt.timedelta(days=1)
    if roll < 0.7:
        return "ngày kia", "2", base + dt.timedelta(days=2)
    if roll < 0.85:
        n = pick([3, 4, 5, 6, 7, 10])
        return f"{n} ngày nữa", str(n), base + dt.timedelta(days=n)
    target = base + dt.timedelta(days=pick(range(3, 40)))
    return pick([f"ngày {target.isoformat()}", f"ngày {target.day}/{target.month}/{target.year}"]), target.isoformat(), target


def say_day(d: dt.date, base: dt.date) -> str:
    delta = (d - base).days
    return "hôm nay" if delta == 0 else "ngày mai" if delta == 1 else f"ngày {d.day}/{d.month}"


# ---------- content pools (kept apart from the eval prompts) ----------

NOTES = [
    "mã số thuế công ty là 0312345678", "số tài khoản Vietcombank của mẹ là 0071000123456", "mật khẩu két sắt là 4-8-15-16",
    "bé Na dị ứng đậu phộng", "nhóm máu của mình là O+", "số khung xe máy là RLHJF1234", "mã wifi quán cà phê là camon123",
    "địa chỉ nhà cô Lan là 12 Nguyễn Trãi, Quận 5", "sinh nhật vợ là 14 tháng 3", "số đo vòng eo là 78 cm",
    "mã đặt chỗ chuyến bay là QH7PLM", "số điện thoại thợ sửa ống nước là 0903 111 222", "thuốc huyết áp của bố uống 1 viên mỗi sáng",
    "ý tưởng mở lớp dạy tiếng Anh online cho người đi làm", "cuốn sách cần mua là Đắc Nhân Tâm", "mật khẩu máy tính công ty là Xuan!2027",
    "chỗ để chìa khoá dự phòng là dưới chậu cây trước cửa", "số bảo hiểm xã hội là 7912345678", "cỡ áo của con trai là size 130",
    "hạn đăng kiểm xe ô tô là tháng 8 năm sau", "công thức nước chấm: 1 đường, 1 chanh, 2 nước mắm, 3 nước", "mã giảm giá Shopee là TET50K",
    "biển số xe của sếp là 51H-678.90", "giờ đón con ở trường là 16:45", "số phòng khách sạn là 1208", "tên bác sĩ nha khoa là bác sĩ Hùng",
    "số hợp đồng bảo hiểm là BH-2027-00451", "chiều cao của bé Bin là 112 cm", "quán bún bò ngon ở 45 Lê Lợi", "pass cổng chung cư là 2580#",
]
NOTE_ASKS = [
    ("Nhớ giúp {p} {f}", 1), ("Ghi lại giúp {p}: {f}", 1), ("Lưu ghi chú: {f}", 1), ("{F}, lưu lại giùm {p}", 1), ("note lại {f}", 1),
    ("Ghi nhớ là {f}", 1), ("{F}. Nhớ giúp {p} nha", 1), ("lưu lại nè: {f}", 1), ("Bạn nhớ hộ {p} {f}", 1), ("Ghi chú: {f}", 1),
]
NOTE_LOOKUPS = [
    ("Mã số thuế công ty mình là gì nhỉ?", "mã số thuế", "Mã số thuế công ty là 0312345678", "Mã số thuế công ty là 0312345678."),
    ("Số tài khoản của mẹ là bao nhiêu, mình có lưu rồi", "số tài khoản mẹ", "Số tài khoản Vietcombank của mẹ là 0071000123456", "Số tài khoản Vietcombank của mẹ là 0071000123456."),
    ("Bé Na dị ứng với gì ấy nhỉ?", "dị ứng", "Bé Na dị ứng đậu phộng", "Bé Na dị ứng đậu phộng."),
    ("Mã đặt chỗ chuyến bay của mình là gì?", "mã đặt chỗ", "Mã đặt chỗ chuyến bay là QH7PLM", "Mã đặt chỗ chuyến bay là QH7PLM."),
    ("Hôm trước mình nhờ nhớ số thợ sửa ống nước, số mấy vậy?", "thợ sửa ống nước", "Số điện thoại thợ sửa ống nước là 0903 111 222", "Số thợ sửa ống nước là 0903 111 222."),
    ("Chìa khoá dự phòng mình để ở đâu?", "chìa khoá", "Chỗ để chìa khoá dự phòng là dưới chậu cây trước cửa", "Chìa khoá dự phòng để dưới chậu cây trước cửa."),
    ("Sinh nhật vợ mình ngày nào, mình lưu rồi đó", "sinh nhật vợ", "Sinh nhật vợ là 14 tháng 3", "Sinh nhật vợ bạn là 14 tháng 3."),
    ("Con trai mình mặc áo size mấy?", "cỡ áo", "Cỡ áo của con trai là size 130", "Con trai bạn mặc áo size 130."),
    ("Mã giảm giá Shopee mình lưu là gì?", "mã giảm giá", "Mã giảm giá Shopee là TET50K", "Mã giảm giá Shopee là TET50K."),
    ("Pass cổng chung cư là gì nhỉ", "cổng chung cư", "Pass cổng chung cư là 2580#", "Pass cổng chung cư là 2580#."),
    ("Số hợp đồng bảo hiểm của mình là gì?", "hợp đồng bảo hiểm", "Số hợp đồng bảo hiểm là BH-2027-00451", "Số hợp đồng bảo hiểm là BH-2027-00451."),
    ("Mấy giờ đón con ở trường, mình có ghi lại", "đón con", "Giờ đón con ở trường là 16:45", "Giờ đón con ở trường là 16:45."),
    ("Công thức nước chấm mình lưu thế nào?", "nước chấm", "Công thức nước chấm: 1 đường, 1 chanh, 2 nước mắm, 3 nước", "Công thức nước chấm: 1 đường, 1 chanh, 2 nước mắm, 3 nước."),
    ("What's my flight booking code? I saved it.", "booking code", "Mã đặt chỗ chuyến bay là QH7PLM", "Your flight booking code is QH7PLM."),
]
NOTE_MISSES = [
    ("Mật khẩu Netflix mình lưu là gì?", "Netflix"), ("Số CCCD của mình là bao nhiêu nhỉ, mình có nhờ nhớ chưa?", "CCCD"),
    ("Mình có lưu địa chỉ nhà chú Ba không?", "chú Ba"), ("Mã PIN thẻ ATM mình ghi lại là gì", "mã PIN"),
]
TASKS = [
    "mua gạo", "gửi email cho đối tác", "đóng học phí cho con", "sửa vòi nước", "đặt bánh sinh nhật", "gia hạn bảo hiểm xe", "trả sách thư viện",
    "nộp hồ sơ xin visa", "gọi điện cho bà ngoại", "thay nhớt xe máy", "đổi bình nước", "chuyển tiền nhà", "mua quà cưới", "dọn tủ lạnh",
    "in tài liệu họp", "đặt lịch cắt tóc", "nộp tờ khai thuế", "mua thuốc cho mẹ", "giặt rèm cửa", "backup ảnh điện thoại", "soạn slide thuyết trình",
    "đi lấy áo ở tiệm may", "tưới cây", "mua vé xem phim", "ôn bài thi lái xe", "đăng ký lớp yoga", "làm lại thẻ ngân hàng", "viết báo cáo tuần",
]
TASKS_EN = ["buy groceries", "send the invoice", "renew my passport", "call the dentist", "pay the electricity bill", "book a haircut"]
REMINDERS = [
    "uống nước", "gọi cho mẹ", "tắt máy giặt", "lấy bánh trong lò", "đi đón con", "uống vitamin", "họp nhóm", "khoá cửa", "đổ rác",
    "cho mèo ăn", "sạc pin dự phòng", "gửi báo cáo", "đo huyết áp", "rút quần áo", "kiểm tra email", "tập thể dục", "đi ngủ sớm", "nấu cơm",
    "uống thuốc dạ dày", "đem ô theo", "gọi xe ra sân bay", "tắt điều hoà",
]
REMINDERS_EN = ["take my medicine", "call mom", "check the oven", "leave for the airport", "drink water", "join the standup"]
EVENTS = [
    "Họp phụ huynh", "Khám sức khoẻ định kỳ", "Phỏng vấn ứng viên", "Cà phê với anh Minh", "Họp giao ban", "Đám cưới bạn Hương",
    "Tập gym", "Học tiếng Nhật", "Gặp luật sư", "Đi siêu thị với mẹ", "Review dự án quý 1", "Sinh nhật bé Bống", "Tiêm phòng cho con",
    "Demo sản phẩm cho khách", "Ăn trưa với đối tác", "Bảo dưỡng ô tô",
]
# (topic as asked, search query, file name, passage the tool returns, answer body)
DOC_TOPICS = [
    ("thời hạn bảo hành máy lạnh", "bảo hành máy lạnh", "phieu-bao-hanh.pdf", "Thời hạn bảo hành máy lạnh là 24 tháng kể từ ngày lắp đặt, riêng máy nén bảo hành 60 tháng.", "máy lạnh được bảo hành 24 tháng kể từ ngày lắp đặt; riêng máy nén là 60 tháng."),
    ("cách tính lương tháng 13", "lương tháng 13", "quy-che-luong.docx", "Lương tháng 13 bằng một tháng lương cơ bản, chi trả trước Tết Nguyên đán cho nhân viên làm đủ 12 tháng.", "lương tháng 13 bằng một tháng lương cơ bản, trả trước Tết Nguyên đán cho nhân viên làm đủ 12 tháng."),
    ("phí quản lý chung cư", "phí quản lý", "noi-quy-chung-cu.pdf", "Phí quản lý là 12.000 đồng/m2/tháng, đóng trước ngày 10 hàng tháng.", "phí quản lý là 12.000 đồng/m2/tháng, đóng trước ngày 10 hàng tháng."),
    ("thời gian thử việc", "thử việc", "hop-dong-lao-dong.pdf", "Thời gian thử việc là 60 ngày, hưởng 85% mức lương chính thức.", "thời gian thử việc là 60 ngày, hưởng 85% lương chính thức."),
    ("điều kiện hoàn tiền khoá học", "hoàn tiền", "dieu-khoan-khoa-hoc.pdf", "Học viên được hoàn 100% học phí nếu huỷ trước ngày khai giảng 7 ngày, 50% nếu huỷ trong tuần đầu.", "học viên được hoàn 100% học phí nếu huỷ trước khai giảng 7 ngày, 50% nếu huỷ trong tuần đầu."),
    ("lãi suất vay mua nhà", "lãi suất vay", "hop-dong-vay.pdf", "Lãi suất ưu đãi 7,5%/năm trong 12 tháng đầu, sau đó thả nổi theo lãi suất cơ sở cộng 3,2%.", "lãi suất là 7,5%/năm trong 12 tháng đầu, sau đó thả nổi bằng lãi suất cơ sở cộng 3,2%."),
    ("giờ làm việc mùa hè", "giờ làm việc mùa hè", "so-tay-nhan-vien.pdf", "Từ tháng 5 đến tháng 8, giờ làm việc từ 7:30 đến 16:30, nghỉ trưa 60 phút.", "từ tháng 5 đến tháng 8 giờ làm việc là 7:30 đến 16:30, nghỉ trưa 60 phút."),
    ("hạn nộp đồ án", "hạn nộp đồ án", "de-cuong-mon-hoc.docx", "Hạn nộp đồ án cuối kỳ là 23:59 ngày 15/6, nộp trễ bị trừ 10% mỗi ngày.", "hạn nộp đồ án cuối kỳ là 23:59 ngày 15/6; nộp trễ bị trừ 10% mỗi ngày."),
    ("liều dùng thuốc hạ sốt cho trẻ em", "liều dùng hạ sốt", "huong-dan-su-dung-thuoc.pdf", "Trẻ em dùng 10 đến 15 mg/kg mỗi lần, cách nhau 4 đến 6 giờ, không quá 5 lần trong 24 giờ.", "trẻ em dùng 10 đến 15 mg/kg mỗi lần, cách nhau 4 đến 6 giờ, không quá 5 lần trong 24 giờ."),
    ("ngân sách marketing", "ngân sách marketing", "ke-hoach-du-an.pdf", "Ngân sách marketing năm là 1,8 tỷ đồng, trong đó 40% cho quảng cáo trực tuyến.", "ngân sách marketing năm là 1,8 tỷ đồng, trong đó 40% dành cho quảng cáo trực tuyến."),
    ("thời hạn báo trước khi nghỉ việc", "báo trước nghỉ việc", "hop-dong-lao-dong.pdf", "Người lao động phải báo trước ít nhất 30 ngày khi đơn phương chấm dứt hợp đồng.", "người lao động phải báo trước ít nhất 30 ngày khi đơn phương chấm dứt hợp đồng."),
    ("quy định gửi xe qua đêm", "gửi xe qua đêm", "noi-quy-chung-cu.pdf", "Xe máy gửi qua đêm thu 5.000 đồng/lượt, ô tô 30.000 đồng/lượt, cổng đóng lúc 23:00.", "gửi xe qua đêm là 5.000 đồng/lượt với xe máy và 30.000 đồng/lượt với ô tô; cổng đóng lúc 23:00."),
    ("mức phạt trả phòng trễ", "trả phòng trễ", "hop-dong-thue-phong.pdf", "Trả phòng sau 12:00 tính thêm 50% giá phòng, sau 18:00 tính thêm một đêm.", "trả phòng sau 12:00 bị tính thêm 50% giá phòng, sau 18:00 tính thêm một đêm."),
    ("chế độ thai sản", "thai sản", "so-tay-nhan-vien.pdf", "Nhân viên nữ được nghỉ thai sản 6 tháng, nhân viên nam được nghỉ 5 ngày làm việc khi vợ sinh.", "nhân viên nữ được nghỉ thai sản 6 tháng; nhân viên nam được nghỉ 5 ngày làm việc khi vợ sinh."),
    ("điểm chuẩn qua môn", "điểm qua môn", "de-cuong-mon-hoc.docx", "Sinh viên qua môn khi điểm tổng kết từ 4,0 trở lên và điểm thi cuối kỳ không dưới 3,0.", "sinh viên qua môn khi điểm tổng kết từ 4,0 trở lên và điểm thi cuối kỳ không dưới 3,0."),
    ("tiến độ thanh toán đợt 2", "thanh toán đợt 2", "hop-dong-mua-ban.pdf", "Đợt 2 thanh toán 30% giá trị hợp đồng trong vòng 15 ngày kể từ ngày ký biên bản nghiệm thu.", "đợt 2 thanh toán 30% giá trị hợp đồng trong vòng 15 ngày kể từ ngày ký biên bản nghiệm thu."),
]
DOC_ASKS = [
    "Trong tài liệu của {p}, {t} là thế nào?", "Tìm trong file xem {t}", "Tài liệu {p} thêm có nói gì về {t} không?", "Tra giúp {p} trong tài liệu: {t}",
    "Theo tài liệu thì {t} ra sao?", "File của {p} ghi {t} thế nào?", "Tìm trong tài liệu phần {t}", "Xem trong mấy file {p} thêm, {t} là gì",
    "{T} trong tài liệu ghi sao vậy?", "Hỏi tài liệu: {t}", "Kiểm tra trong file giúp {p} về {t}",
]
EN_TOPICS = {"thời gian thử việc": "probation period", "thời hạn báo trước khi nghỉ việc": "notice period for resignation", "phí quản lý chung cư": "building management fee"}
EN_ANSWERS = {
    "thời gian thử việc": "the probation period is 60 days at 85% of the full salary.",
    "thời hạn báo trước khi nghỉ việc": "you must give at least 30 days' notice before resigning.",
    "phí quản lý chung cư": "the management fee is 12,000 VND per square metre per month, due before the 10th.",
}
DOC_MISSES = [("Trong tài liệu của mình có ghi gì về bãi đỗ xe khách không?", "bãi đỗ xe khách"), ("Tìm trong file xem có nói về thưởng doanh số không", "thưởng doanh số"), ("Trong tài liệu của mình có nói về chính sách thú cưng không?", "thú cưng"), ("Tìm trong file xem có điều khoản phạt chậm thanh toán không", "phạt chậm thanh toán")]
DOC_FILES = ["hop-dong-lao-dong.pdf", "phieu-bao-hanh.pdf", "ke-hoach-du-an.pdf", "so-tay-nhan-vien.pdf", "noi-quy-chung-cu.pdf", "ghi-chu-hop.txt"]
SKILLS = [
    ("viet-bao-cao", "Viết báo cáo công việc ngắn gọn", "Viết báo cáo gồm 3 phần: Đã làm, Đang làm, Vướng mắc. Mỗi phần tối đa 3 gạch đầu dòng, câu ngắn.", "soạn báo cáo tuần: đã xong giao diện đăng nhập, đang làm thanh toán, vướng API ngân hàng", "**Đã làm**\n- Hoàn thành giao diện đăng nhập\n\n**Đang làm**\n- Tính năng thanh toán\n\n**Vướng mắc**\n- API ngân hàng chưa kết nối được"),
    ("dat-ten-san-pham", "Gợi ý tên sản phẩm", "Đưa ra đúng 3 tên, mỗi tên tối đa 2 từ, kèm một câu giải thích ngắn.", "đặt tên cho quán trà sữa của mình", "1. **Trà Mây**: nhẹ nhàng, dễ nhớ.\n2. **Ngọt Lịm**: gợi vị ngọt của trà sữa.\n3. **Sữa Nhà**: gần gũi, thân thiện."),
    ("tom-tat-cuoc-hop", "Tóm tắt nội dung cuộc họp", "Tóm tắt thành 2 mục: Quyết định và Việc cần làm (ghi rõ ai làm).", "tóm tắt: họp chốt ra mắt ngày 20, Lan làm banner, Tùng viết bài PR", "**Quyết định**\n- Ra mắt ngày 20\n\n**Việc cần làm**\n- Lan: làm banner\n- Tùng: viết bài PR"),
]
STATUS_ASKS = [
    ("Máy còn bao nhiêu pin?", "pin"), ("Điện thoại đang sạc không vậy?", "sac"), ("Bộ nhớ máy còn trống nhiều không?", "disk"),
    ("Kiểm tra giúp mình tình trạng máy", "all"), ("mình có đang kết nối mạng không", "net"), ("Máy đang ở chế độ tiết kiệm pin à?", "low"),
    ("Còn đủ chỗ để tải thêm model 3 GB không?", "disk"), ("Pin còn đủ dùng tới tối không, xem giúp", "pin"), ("How much battery is left?", "pin_en"),
    ("Is the phone on Wi-Fi right now?", "net_en"), ("dung lượng trống còn bao nhiêu GB", "disk"), ("xem pin giùm", "pin"),
]
DATE_ASKS = [
    "Hôm nay là ngày mấy?", "Mấy giờ rồi bạn?", "Hôm nay thứ mấy nhỉ", "Bây giờ là mấy giờ ở đây?", "Nay ngày bao nhiêu tháng mấy rồi?",
    "cho mình hỏi giờ hiện tại", "Hôm nay có phải cuối tuần không?", "Tháng này là tháng mấy?", "Năm nay là năm bao nhiêu?", "What time is it?",
    "What day of the week is it?", "giờ là mấy h r", "Hôm nay ngày âm hay dương bao nhiêu, cho mình ngày dương",
]
CHARTS = [
    ("bar", "Doanh số theo quý", ["Q1", "Q2", "Q3", "Q4"], "tỷ"), ("line", "Nhiệt độ trong tuần", ["T2", "T3", "T4", "T5", "T6"], "°C"),
    ("pie", "Cơ cấu chi phí", ["Lương", "Thuê nhà", "Marketing", "Khác"], "%"), ("bar", "Số bước chân", ["Thứ 2", "Thứ 3", "Thứ 4"], "bước"),
    ("line", "Điểm thi thử", ["Lần 1", "Lần 2", "Lần 3", "Lần 4"], "điểm"), ("pie", "Thời gian trong ngày", ["Ngủ", "Làm việc", "Giải trí"], "giờ"),
    ("bar", "Lượng khách", ["Tháng 4", "Tháng 5", "Tháng 6"], "người"), ("line", "Giá điện", ["2024", "2025", "2026"], "đồng/kWh"),
    ("bar", "Điểm các môn", ["Toán", "Văn", "Anh", "Lý"], "điểm"), ("pie", "Thị phần", ["Hãng A", "Hãng B", "Hãng C"], "%"),
]
CHART_WORD = {"bar": "cột", "line": "đường", "pie": "tròn"}
PLAIN = [
    ("Xin chào!", "Chào bạn! Mình là xEdge, trợ lý AI chạy ngay trên điện thoại của bạn. Bạn cần mình giúp gì?"),
    ("Bạn làm được những gì?", "Mình có thể trả lời câu hỏi, tính toán, lưu và tìm ghi chú, quản lý việc cần làm, hẹn nhắc việc, xem và thêm lịch, đọc tài liệu bạn thêm vào, xem tình trạng máy và vẽ biểu đồ."),
    ("Giải thích lạm phát là gì trong 2 câu", "Lạm phát là hiện tượng giá cả hàng hoá và dịch vụ tăng lên theo thời gian. Khi đó cùng một số tiền mua được ít thứ hơn trước."),
    ("Thủ đô của Úc là thành phố nào?", "Thủ đô của Úc là Canberra."),
    ("Viết một câu chúc mừng năm mới cho đồng nghiệp", "Chúc bạn năm mới nhiều sức khoẻ, công việc thuận lợi và luôn vui vẻ!"),
    ("Dịch sang tiếng Anh: Hẹn gặp lại bạn vào tuần sau", "See you next week."),
    ("Cảm ơn bạn nhiều", "Không có gì, bạn cần gì cứ nhắn mình nhé!"),
    ("Sự khác nhau giữa virus và vi khuẩn?", "Vi khuẩn là sinh vật đơn bào tự sống và sinh sản được, thường trị bằng kháng sinh. Virus nhỏ hơn nhiều, phải ký sinh trong tế bào mới nhân lên được, và kháng sinh không có tác dụng với virus."),
    ("Gợi ý 3 món ăn tối đơn giản", "1. Trứng chiên cà chua\n2. Canh rau cải thịt bằm\n3. Đậu hũ sốt cà"),
    ("Sửa chính tả giúp: hom nay troi dep qua", "Hôm nay trời đẹp quá."),
    ("1 km bằng bao nhiêu mét?", "1 km bằng 1.000 mét."),
    ("Viết lại câu này cho lịch sự hơn: gửi file cho tôi ngay", "Bạn vui lòng gửi file cho mình sớm giúp nhé, cảm ơn bạn."),
    ("Ai viết Truyện Kiều?", "Truyện Kiều do Nguyễn Du sáng tác."),
    ("Tóm tắt trong 1 câu: Họp dời sang thứ Năm vì sếp đi công tác, mọi người chuẩn bị số liệu quý.", "Cuộc họp dời sang thứ Năm do sếp đi công tác, mọi người cần chuẩn bị số liệu quý."),
    ("Nước sôi ở bao nhiêu độ C?", "Ở áp suất khí quyển tiêu chuẩn, nước sôi ở 100 °C."),
    ("Đặt giúp mình một cái tên cho chú chó con", "Bạn thử tên Mochi nhé: ngắn, dễ gọi và đáng yêu."),
    ("Tại sao bầu trời màu xanh?", "Vì ánh sáng xanh có bước sóng ngắn nên bị các phân tử khí trong khí quyển tán xạ mạnh hơn các màu khác, khiến bầu trời trông có màu xanh."),
    ("ok", "Vâng, bạn cần gì thêm cứ nói mình nhé."),
    ("Bạn chạy trên mạng hay trên máy?", "Mình chạy ngay trên điện thoại của bạn, không cần gửi nội dung trò chuyện lên máy chủ."),
    ("Kể một câu đùa ngắn", "Tại sao máy tính hay bị lạnh? Vì nó để cửa sổ mở suốt."),
    ("Hello, who are you?", "Hi! I'm xEdge, an AI assistant running right on your phone. How can I help?"),
    ("Translate to Vietnamese: Where is the nearest pharmacy?", "Nhà thuốc gần nhất ở đâu?"),
    ("What is the capital of Canada?", "The capital of Canada is Ottawa."),
    ("Thanks!", "You're welcome!"),
    ("Viết công thức tính diện tích hình tròn", "Diện tích hình tròn: S = π × r², với r là bán kính."),
    ("Nên uống bao nhiêu nước mỗi ngày?", "Người lớn thường cần khoảng 1,5 đến 2 lít nước mỗi ngày, nhiều hơn khi vận động hoặc trời nóng."),
    ("Viết caption ngắn cho ảnh đi biển", "Nắng vàng, biển xanh và mình."),
    ("Từ đồng nghĩa với 'vui vẻ' là gì?", "Một số từ đồng nghĩa: vui tươi, phấn khởi, hân hoan."),
]
WEB = [
    "Giá xăng hôm nay bao nhiêu?", "Thời tiết Hà Nội ngày mai thế nào?", "Tỷ giá đô la hôm nay là bao nhiêu?", "Kết quả trận Việt Nam tối qua?",
    "Tin tức mới nhất về bão số 3", "Giá Bitcoin bây giờ là bao nhiêu", "Tìm trên mạng quán phở ngon ở Quận 1", "Hôm nay có tin gì hot không?",
    "iPhone mới nhất giá bao nhiêu?", "Lịch chiếu phim rạp cuối tuần này", "Search giúp mình giá vé máy bay đi Phú Quốc", "Giá vàng SJC hiện tại",
    "Ai vừa thắng giải Quả bóng vàng năm nay?", "Chỉ số VN-Index hôm nay", "What's the weather in Saigon today?", "Latest news about the stock market?",
]
WEB_REPLY_VI = [
    "Mình không tra được trên mạng vì chưa có công cụ tìm kiếm web. Bạn có thể bật một máy chủ tìm kiếm trong phần MCP rồi hỏi lại nhé.",
    "Hiện mình không tra cứu trực tuyến được nên không có số liệu mới nhất. Nếu bạn bật công cụ tìm kiếm web (MCP), mình sẽ tra giúp.",
    "Mình chưa có công cụ tìm kiếm web nên không tra được thông tin này trên mạng.",
]
WEB_REPLY_EN = "I can't look that up online because no web search tool is enabled. You can turn one on under MCP and ask again."


# ---------- generators ----------

def g_save_note() -> Turn:
    fact = pick(NOTES)
    template, _ = pick(NOTE_ASKS)
    user = template.format(p=pick(PRONOUNS), f=fact, F=fact[0].upper() + fact[1:])
    text = fact[0].upper() + fact[1:]
    reply = pick([f"Đã lưu ghi chú: {text}.", f"Mình đã lưu lại: {text}.", "Đã lưu vào ghi chú của bạn."])
    return Turn(casual(user)).call(("save_note", {"text": text}, {"saved": True, "id": rng.randrange(1, 60)})).say(reply)


def g_search_notes() -> Turn:
    roll = rng.random()
    date = today().isoformat()
    if roll < 0.15:
        user = pick(["Xem ghi chú gần đây của mình", "Mình đã lưu những ghi chú gì?", "Liệt kê ghi chú mới nhất", "cho xem mấy cái note mình lưu"])
        notes = [{"id": i + 1, "text": n[0].upper() + n[1:], "date": date} for i, n in enumerate(rng.sample(NOTES, 3))]
        return Turn(casual(user)).call(("search_notes", {}, {"count": 3, "notes": notes})).say("Ghi chú gần đây của bạn:\n" + "\n".join(f"- {n['text']}" for n in notes))
    if roll < 0.3:
        user, query = pick(NOTE_MISSES)
        return Turn(casual(user)).call(("search_notes", {"query": query}, {"count": 0, "notes": []})).say(f"Mình không tìm thấy ghi chú nào về {query}. Bạn muốn lưu bây giờ không?")
    if rng.random() < 0.1:
        user, query, note, answer = pick([n for n in NOTE_LOOKUPS if n[3].startswith("Your")])
        return Turn(user, "en").call(("search_notes", {"query": query}, {"count": 1, "notes": [{"id": rng.randrange(1, 40), "text": note, "date": date}]})).say(answer)
    fact = pick([n for n in NOTES if " là " in n])
    topic, value = fact.split(" là ", 1)
    p = pick(PRONOUNS)
    user = pick([f"{topic[0].upper() + topic[1:]} là gì nhỉ?", f"{p.capitalize()} có lưu {topic}, là gì vậy?", f"Hôm trước {p} nhờ nhớ {topic}, nhắc lại giúp", f"Tìm ghi chú về {topic}", f"{topic} {p} lưu là gì", f"Cho {p} hỏi lại {topic}", f"{p.capitalize()} quên mất {topic} rồi, xem ghi chú giúp"])
    note = fact[0].upper() + fact[1:]
    return Turn(casual(user)).call(("search_notes", {"query": topic}, {"count": 1, "notes": [{"id": rng.randrange(1, 40), "text": note, "date": date}]})).say(f"{note}.")


def g_add_task() -> Turn:
    base = today()
    if rng.random() < 0.12:
        title = pick(TASKS_EN)
        due_en = pick([None, "today", "tomorrow"])
        user = pick([f"Add a task to {title}", f"Put '{title}' on my to-do list"]) + (f" for {due_en}" if due_en else "")
        due_date = None if not due_en else (base + dt.timedelta(days=due_en == "tomorrow")).isoformat()
        args = {"title": title.capitalize(), **({"due": due_en} if due_en else {})}
        return Turn(user, "en").call(("add_task", args, {"added": True, "id": rng.randrange(1, 30), "title": args["title"], "due": due_date})).say(f"Added \"{args['title']}\" to your tasks" + (f", due {due_en}." if due_en else "."))
    if rng.random() < 0.12:
        a, b = rng.sample(TASKS, 2)
        user = pick([f"Thêm 2 việc: {a} và {b}", f"Thêm việc {a}, với cả {b} nữa", f"Ghi vào việc cần làm: {a}; {b}"])
        calls = [("add_task", {"title": t.capitalize()}, {"added": True, "id": i, "title": t.capitalize(), "due": None}) for i, t in ((7, a), (8, b))]
        return Turn(casual(user)).call(*calls).say(f"Đã thêm 2 việc: {a} và {b}.")
    title = pick(TASKS)
    cap = title.capitalize()
    if rng.random() < 0.35:
        user = pick([f"Thêm việc {title}", f"Thêm {title} vào danh sách việc cần làm", f"todo: {title}", f"Ghi việc cần làm: {title}", f"Tạo việc {title}{pick(SUFFIX)}", f"{pick(PRONOUNS).capitalize()} cần {title}, thêm vào việc cần làm"])
        return Turn(casual(user)).call(("add_task", {"title": cap}, {"added": True, "id": rng.randrange(1, 30), "title": cap, "due": None})).say(pick([f"Đã thêm việc \"{cap}\".", f"Mình đã thêm \"{cap}\" vào việc cần làm."]))
    phrase, arg, date = day(base)
    while arg is None:
        phrase, arg, date = day(base)
    p = pick(PRONOUNS)
    user = pick([f"{phrase.capitalize()} {p} phải {title}, thêm vào việc cần làm", f"Thêm việc {title} {phrase}", f"todo {phrase}: {title}", f"Ghi việc {title}, hạn {phrase}", f"Nhớ thêm việc {title} cho {phrase}{pick(SUFFIX)}"])
    result = {"added": True, "id": rng.randrange(1, 30), "title": cap, "due": date.isoformat()}
    return Turn(casual(user)).call(("add_task", {"title": cap, "due": arg}, result)).say(f"Đã thêm việc \"{cap}\", hạn {say_day(date, base)}.")


def task_list(base: dt.date, must: str | None = None) -> list[dict]:
    titles = rng.sample([t for t in TASKS if t != must], pick([1, 2, 3, 4]))
    if must:
        titles.insert(rng.randrange(len(titles) + 1), must)
    return [{"id": i + 1 + rng.randrange(2) * 10, "title": t.capitalize(), "due": pick([None, (base + dt.timedelta(days=rng.randrange(5))).isoformat()])} for i, t in enumerate(titles)]


def g_list_tasks() -> Turn:
    base = today()
    en = rng.random() < 0.1
    user = pick(["What's on my to-do list?", "Show my open tasks"]) if en else pick(["Mình còn những việc gì cần làm?", "Xem danh sách việc cần làm", "Còn việc nào chưa xong không?", "Liệt kê việc đang dang dở", "todo list của mình có gì", "Cho mình xem các việc chưa làm", "việc cần làm hôm nay và mấy hôm tới là gì", "Mình đã thêm những việc nào rồi?"])
    if rng.random() < 0.15:
        return Turn(user if en else casual(user), "en" if en else "vi").call(("list_tasks", {}, {"today": base.isoformat(), "count": 0, "tasks": []})).say("You have no open tasks." if en else "Bạn không còn việc nào chưa xong.")
    tasks = task_list(base)
    lines = "\n".join(f"- {t['title']}" + (f" (hạn {say_day(dt.date.fromisoformat(t['due']), base)})" if t["due"] and not en else f" (due {t['due']})" if t["due"] else "") for t in tasks)
    head = f"You have {len(tasks)} open task{'s' if len(tasks) > 1 else ''}:" if en else f"Bạn còn {len(tasks)} việc chưa xong:"
    return Turn(user if en else casual(user), "en" if en else "vi").call(("list_tasks", {}, {"today": base.isoformat(), "count": len(tasks), "tasks": tasks})).say(f"{head}\n{lines}")


def g_complete_task() -> Turn:
    base = today()
    title = pick(TASKS)
    cap = title.capitalize()
    if rng.random() < 0.45:
        n = rng.randrange(1, 25)
        user = pick([f"Việc số {n} mình làm xong rồi", f"Đánh dấu xong việc {n}", f"Hoàn thành việc có id {n}", f"task {n} done rồi{pick(SUFFIX)}", f"Tick việc số {n} giúp {pick(PRONOUNS)}"])
        if rng.random() < 0.15:
            return Turn(casual(user)).call(("complete_task", {"id": n}, {"error": "task_not_found"})).say(f"Mình không tìm thấy việc số {n}. Bạn muốn mình liệt kê các việc chưa xong không?")
        return Turn(casual(user)).call(("complete_task", {"id": n}, {"completed": True, "id": n, "title": cap, "due": None})).say(f"Đã đánh dấu xong việc \"{cap}\".")
    tasks = task_list(base, must=title)
    tid = next(t["id"] for t in tasks if t["title"] == cap)
    user = pick([f"{pick(PRONOUNS).capitalize()} {title} xong rồi", f"Việc {title} xong rồi, đánh dấu giúp", f"Đã {title} rồi nha", f"xong việc {title} r", f"Gạch việc {title} đi, làm xong rồi"])
    turn = Turn(casual(user)).call(("list_tasks", {}, {"today": base.isoformat(), "count": len(tasks), "tasks": tasks}))
    return turn.call(("complete_task", {"id": tid}, {"completed": True, "id": tid, "title": cap, "due": None})).say(f"Đã đánh dấu xong việc \"{cap}\".")


def g_set_reminder() -> Turn:
    base = today()
    rid = rng.randrange(1, 50)
    if rng.random() < 0.12:
        title = pick(REMINDERS_EN)
        if rng.random() < 0.5:
            phrase, arg, _ = relative("en")
            user = pick([f"Remind me to {title} {phrase}", f"{phrase.capitalize()}, remind me to {title}"])
            when, reply = f"{base.isoformat()} 10:{rng.randrange(10, 59)}", f"OK, I'll remind you to {title} {phrase}."
        else:
            said, hhmm = clock("en")
            arg, user = hhmm, pick([f"Remind me to {title} at {said}", f"Set a reminder at {said} to {title}"])
            when, reply = f"{base.isoformat()} {hhmm}", f"OK, I'll remind you to {title} at {hhmm}."
        return Turn(user, "en").call(("set_reminder", {"title": title.capitalize(), "time": arg}, {"scheduled": True, "id": rid, "title": title.capitalize(), "when": when})).say(reply)
    title = pick(REMINDERS)
    cap = title.capitalize()
    p = pick(PRONOUNS)
    if rng.random() < 0.08:
        user = pick([f"Nhắc {p} {title}", f"Đặt nhắc nhở {title} giúp {p}", f"Hẹn nhắc {title}{pick(SUFFIX)}"])
        return Turn(casual(user)).say(pick([f"Bạn muốn mình nhắc \"{title}\" lúc mấy giờ?", "Bạn muốn nhắc lúc mấy giờ?"]))
    if rng.random() < 0.45:
        phrase, arg, minutes = relative()
        user = pick([f"{phrase.capitalize()} nhắc {p} {title}", f"Nhắc {p} {title} {phrase}", f"Hẹn {phrase} {title}", f"{phrase} kêu {p} {title}{pick(SUFFIX)}", f"Đặt nhắc {title} {phrase}"])
        args = {"title": cap, "time": arg}
        when = dt.datetime.combine(base, dt.time(pick(range(7, 20)), pick(range(60)))) + dt.timedelta(minutes=minutes)
        when_text = when.strftime("%Y-%m-%d %H:%M")
        reply = f"Đã hẹn nhắc \"{cap}\" {phrase} (lúc {when.strftime('%H:%M')})."
    else:
        said, hhmm = clock()
        phrase, darg, date = day(base)
        user = pick([f"Nhắc {p} {title} lúc {said} {phrase}", f"{said.capitalize()} {phrase} nhắc {p} {title}", f"Đặt nhắc nhở {title} vào {said} {phrase}", f"{phrase.capitalize()} {said} kêu {p} {title}{pick(SUFFIX)}", f"Hẹn nhắc {title} {said} {phrase}"])
        user = re.sub(r"\s+", " ", user).strip()
        user = user[0].upper() + user[1:]
        args = {"title": cap, "time": hhmm, **({"date": darg} if darg else {})}
        when_text = f"{date.isoformat()} {hhmm}"
        reply = f"Đã hẹn nhắc \"{cap}\" lúc {hhmm} {say_day(date, base)}."
    if rng.random() < 0.08:
        return Turn(casual(user)).call(("set_reminder", args, {"error": "notifications_not_allowed"})).say("Mình chưa hẹn được vì xEdge chưa có quyền gửi thông báo. Bạn bật quyền thông báo cho xEdge trong Cài đặt rồi thử lại nhé.")
    return Turn(casual(user)).call(("set_reminder", args, {"scheduled": True, "id": rid, "title": cap, "when": when_text})).say(reply)


def g_add_event() -> Turn:
    base = today()
    title = pick(EVENTS)
    said, hhmm = clock()
    phrase, darg, date = day(base)
    if rng.random() < 0.07:
        user = pick([f"Thêm lịch {title.lower()} {phrase or 'ngày mai'}", f"Đặt lịch {title.lower()} giúp mình"])
        return Turn(casual(user)).say("Sự kiện bắt đầu lúc mấy giờ vậy bạn?")
    duration = pick([None, None, 30, 45, 90, 120])
    extra = "" if duration is None else pick([f", khoảng {duration} phút", f" trong {duration} phút", f", kéo dài {duration} phút"]) if duration != 120 or rng.random() < 0.5 else pick([", khoảng 2 tiếng", " trong 2 tiếng"])
    user = pick([f"Thêm vào lịch: {title} lúc {said} {phrase}{extra}", f"Đặt lịch {title.lower()} {said} {phrase}{extra}", f"Tạo sự kiện {title} vào {said} {phrase}{extra}", f"{phrase.capitalize()} {said} có {title.lower()}, thêm vào lịch giúp{extra}", f"Lên lịch {title.lower()} {phrase} lúc {said}{extra}"])
    user = re.sub(r"\s+", " ", user).replace(" ,", ",").strip()
    user = user[0].upper() + user[1:]
    args = {"title": title, "time": hhmm, **({"date": darg} if darg else {}), **({"duration_minutes": str(duration)} if duration else {})}
    start = dt.datetime.combine(date, dt.time.fromisoformat(hhmm))
    end = start + dt.timedelta(minutes=duration or 60)
    if rng.random() < 0.1:
        error = pick(["user_declined", "calendar_not_allowed"])
        reply = "Bạn đã huỷ nên mình chưa thêm sự kiện vào lịch." if error == "user_declined" else "Mình chưa thêm được vì xEdge chưa có quyền truy cập lịch. Bạn cấp quyền Lịch trong Cài đặt rồi thử lại nhé."
        return Turn(casual(user)).call(("add_calendar_event", args, {"error": error})).say(reply)
    result = {"added": True, "title": title, "start": start.strftime("%Y-%m-%d %H:%M"), "end": end.strftime("%Y-%m-%d %H:%M")}
    return Turn(casual(user)).call(("add_calendar_event", args, result)).say(f"Đã thêm \"{title}\" vào lịch: {hhmm} đến {end.strftime('%H:%M')} {say_day(date, base)}.")


def g_list_events() -> Turn:
    base = today()
    phrase, darg, date = day(base)
    label = phrase or "hôm nay"
    user = pick([f"Lịch {label} của mình có gì?", f"{label.capitalize()} mình có lịch hẹn nào không?", f"Xem lịch {label}", f"{label.capitalize()} có bận gì không nhỉ", f"Kiểm tra lịch {label} giúp mình"])
    events = [{"title": t, "start": f"{h:02d}:00", "end": f"{h + 1:02d}:00"} for t, h in zip(rng.sample(EVENTS, pick([0, 1, 2, 3])), sorted(rng.sample(range(7, 21), 3)))]
    result = {"date": date.isoformat(), "count": len(events), "events": events}
    if not events:
        reply = f"{say_day(date, base).capitalize()} bạn không có sự kiện nào trong lịch."
    else:
        reply = f"Lịch {say_day(date, base)} của bạn:\n" + "\n".join(f"- {e['start']} đến {e['end']}: {e['title']}" for e in events)
    return Turn(casual(user)).call(("list_calendar_events", {"date": darg} if darg else {}, result)).say(reply)


def g_search_docs() -> Turn:
    roll = rng.random()
    if roll < 0.12:
        user, query = pick(DOC_MISSES)
        return Turn(casual(user)).call(("search_docs", {"query": query}, {"count": 0, "results": []})).say(f"Mình không tìm thấy nội dung nào về {query} trong tài liệu bạn đã thêm.")
    if roll < 0.2:
        topic, query, *_ = pick(DOC_TOPICS)
        user = pick(DOC_ASKS).format(p=pick(PRONOUNS), t=topic, T=topic[0].upper() + topic[1:])
        return Turn(casual(user)).call(("search_docs", {"query": query}, {"error": "no_documents", "hint": "Người dùng chưa thêm tài liệu nào (tab Nguồn)."})).say("Bạn chưa thêm tài liệu nào. Bạn thêm tài liệu ở tab Nguồn rồi hỏi lại mình nhé.")
    topic, query, name, snippet, body = pick(DOC_TOPICS)
    hit = {"doc": f"d{rng.randrange(1, 9)}", "name": name, "part": rng.randrange(1, 4), "parts": 4, "snippet": snippet}
    if rng.random() < 0.08:
        user = pick([f"According to my documents, what is the {EN_TOPICS.get(topic, topic)}?", f"Search my files for the {EN_TOPICS.get(topic, topic)}"])
        if topic in EN_TOPICS:
            return Turn(user, "en").call(("search_docs", {"query": query}, {"count": 1, "results": [hit]})).say(f"According to {name}: {EN_ANSWERS[topic]}")
    user = pick(DOC_ASKS).format(p=pick(PRONOUNS), t=topic, T=topic[0].upper() + topic[1:])
    return Turn(casual(user)).call(("search_docs", {"query": query}, {"count": 1, "results": [hit]})).say(f"Theo {name}, {body}")


def g_read_doc() -> Turn:
    files = rng.sample(DOC_FILES, pick([2, 3, 4]))
    if rng.random() < 0.5:
        user = pick(["Mình đã thêm những tài liệu nào?", "Liệt kê tài liệu đang có", "Có những file nào trong phần Nguồn?", "Xem danh sách tài liệu của mình", "List my documents"])
        docs = [{"doc": f"d{i + 1}", "name": f, "parts": rng.randrange(1, 9)} for i, f in enumerate(files)]
        if user.startswith("List"):
            return Turn(user, "en").call(("read_doc", {}, {"documents": docs})).say("Your documents:\n" + "\n".join(f"- {d['name']}" for d in docs))
        return Turn(casual(user)).call(("read_doc", {}, {"documents": docs})).say("Tài liệu bạn đã thêm:\n" + "\n".join(f"- {d['name']}" for d in docs))
    _, _, name, snippet, _ = pick(DOC_TOPICS)
    part = pick([1, 1, 2, 3])
    user = pick([f"Đọc phần {part} của file {name}", f"Mở {name}, phần {part}", f"Cho mình xem phần {part} trong {name}"]) if part > 1 else pick([f"Đọc file {name} giúp mình", f"Mở tài liệu {name}", f"Trong {name} viết gì vậy?"])
    args = {"doc": name, **({"part": str(part)} if part > 1 else {})}
    return Turn(casual(user)).call(("read_doc", args, {"doc": "d2", "name": name, "part": part, "parts": 4, "text": snippet})).say(f"Phần {part} của {name} viết: {snippet}")


def g_read_skill() -> Turn:
    if rng.random() < 0.3:
        user = pick(["Mình đang bật những kỹ năng nào?", "Liệt kê skill đã cài", "Có những kỹ năng gì dùng được?", "xem danh sách kỹ năng"])
        skills = [{"name": s[0], "description": s[1]} for s in rng.sample(SKILLS, 2)]
        return Turn(casual(user)).call(("read_skill", {}, {"skills": skills})).say("Các kỹ năng đang bật:\n" + "\n".join(f"- {s['name']}: {s['description']}" for s in skills))
    name, _, guide, task, output = pick(SKILLS)
    user = pick([f"Dùng kỹ năng {name} để {task}", f"Áp dụng skill {name}: {task}", f"Theo kỹ năng {name}, {task}"])
    return Turn(user).call(("read_skill", {"name": name}, {"name": name, "part": 1, "parts": 1, "text": guide})).say(output)


def g_status() -> Turn:
    user, kind = pick(STATUS_ASKS)
    battery, charging, low = rng.randrange(5, 100), rng.random() < 0.3, rng.random() < 0.2
    free, network = round(rng.uniform(1, 120), 1), pick(["wifi", "wifi", "cellular", "offline"])
    result = {"battery_percent": battery, "charging": charging, "low_power_mode": low, "free_storage_gb": free, "network": network}
    net = {"wifi": "Wi-Fi", "cellular": "mạng di động", "offline": "không có mạng"}[network]
    gb = str(free).replace(".", ",")
    reply = {
        "pin": f"Pin còn {battery}%" + (", đang sạc." if charging else "."),
        "sac": f"{'Có, máy đang sạc' if charging else 'Không, máy không sạc'}; pin hiện {battery}%.",
        "disk": f"Máy còn trống {gb} GB.",
        "net": "Máy đang không có kết nối mạng." if network == "offline" else f"Có, máy đang dùng {net}.",
        "low": f"{'Có, máy đang bật' if low else 'Không, máy không bật'} chế độ tiết kiệm pin; pin còn {battery}%.",
        "all": f"Pin {battery}%{' (đang sạc)' if charging else ''}, còn trống {gb} GB, mạng: {net}.",
        "pin_en": f"The battery is at {battery}%" + (" and charging." if charging else "."),
        "net_en": "Yes, the phone is on Wi-Fi." if network == "wifi" else "No, the phone is offline." if network == "offline" else "No, the phone is on cellular data.",
    }[kind]
    if kind == "disk" and "3 GB" in user:
        reply = f"Máy còn trống {gb} GB, " + ("đủ để tải thêm model 3 GB." if free >= 4 else "không đủ để tải thêm model 3 GB.")
    lang = "en" if kind.endswith("_en") else "vi"
    return Turn(user if lang == "en" else casual(user), lang).call(("get_device_status", {}, result)).say(reply)


def g_datetime() -> Turn:
    user = pick(DATE_ASKS)
    now = dt.datetime.combine(today(), dt.time(pick(range(6, 23)), pick(range(60))))
    wd = now.weekday()
    local = f"{WEEKDAYS_VI[wd]}, {now.day} tháng {now.month}, {now.year} lúc {now:%H:%M}"
    result = {"iso": (now - dt.timedelta(hours=7)).strftime("%Y-%m-%dT%H:%M:00.000Z"), "local": local[0].upper() + local[1:], "weekday": WEEKDAYS_EN[wd], "timeZone": "Asia/Ho_Chi_Minh"}
    lang = "en" if user.startswith("What") else "vi"
    low = user.lower()
    if lang == "en":
        reply = f"It's {now:%H:%M}." if "time" in low else f"Today is {WEEKDAYS_EN[wd]}."
    elif "cuối tuần" in low:
        reply = f"Hôm nay là {WEEKDAYS_VI[wd]}, " + ("đúng là cuối tuần." if wd >= 5 else "chưa phải cuối tuần.")
    elif "giờ" in low or " h " in low:
        reply = f"Bây giờ là {now:%H:%M}."
    elif "thứ" in low:
        reply = f"Hôm nay là {WEEKDAYS_VI[wd]}."
    elif "năm" in low:
        reply = f"Năm nay là năm {now.year}."
    elif "tháng này" in low:
        reply = f"Tháng này là tháng {now.month}."
    else:
        reply = f"Hôm nay là {WEEKDAYS_VI[wd]}, ngày {now.day} tháng {now.month} năm {now.year}."
    return Turn(user if lang == "en" else casual(user), lang).call(("get_current_datetime", {}, result)).say(reply)


def g_weekday_task() -> Turn:
    """A weekday deadline needs today's date first: get_current_datetime, then add_task with the computed date."""
    base = today()
    now = dt.datetime.combine(base, dt.time(pick(range(7, 22)), pick(range(60))))
    target_wd = pick([w for w in range(7) if w != base.weekday()])
    target = base + dt.timedelta(days=(target_wd - base.weekday()) % 7)
    title = pick(TASKS)
    cap = title.capitalize()
    user = pick([f"{WEEKDAYS_VI[target_wd].capitalize()} này phải {title}, thêm vào việc cần làm", f"Thêm việc {title}, hạn {WEEKDAYS_VI[target_wd]} này", f"Ghi việc {title} cho {WEEKDAYS_VI[target_wd]} tới"])
    local = f"{WEEKDAYS_VI[base.weekday()]}, {base.day} tháng {base.month}, {base.year} lúc {now:%H:%M}"
    clock_result = {"iso": (now - dt.timedelta(hours=7)).strftime("%Y-%m-%dT%H:%M:00.000Z"), "local": local[0].upper() + local[1:], "weekday": WEEKDAYS_EN[base.weekday()], "timeZone": "Asia/Ho_Chi_Minh"}
    turn = Turn(casual(user)).call(("get_current_datetime", {}, clock_result))
    turn.call(("add_task", {"title": cap, "due": target.isoformat()}, {"added": True, "id": rng.randrange(1, 30), "title": cap, "due": target.isoformat()}))
    return turn.say(f"Đã thêm việc \"{cap}\", hạn {WEEKDAYS_VI[target_wd]} ngày {target.day}/{target.month}.")


def money() -> tuple[str, int]:
    """An amount as people say it ("2 triệu 4", "350k") with its value."""
    roll = rng.random()
    if roll < 0.3:
        a, b = pick(range(1, 60)), pick(range(1, 10))
        return pick([f"{a} triệu {b}", f"{a}tr{b}"]), a * 1_000_000 + b * 100_000
    if roll < 0.55:
        a = pick(range(1, 900))
        return f"{a} triệu", a * 1_000_000
    if roll < 0.8:
        a = pick(range(15, 990, 5))
        return pick([f"{a}k", f"{a} nghìn", f"{a} ngàn"]), a * 1000
    a = pick(range(100, 9999)) * 1000
    return vn(a), a


def g_calculate() -> Turn:
    roll = rng.random()
    if roll < 0.25:
        pct, (said, value) = pick([5, 8, 10, 12, 15, 20, 25, 30]), money()
        user = pick([f"{pct}% của {said} là bao nhiêu?", f"Tính {pct} phần trăm của {said}", f"Giảm {pct}% trên {said} thì được giảm bao nhiêu tiền?"])
        expr, result = f"{value} * {pct} / 100", value * pct / 100
        reply = f"{pct}% của {said} là {vn(result)} đồng."
    elif roll < 0.45:
        (said, value), n = money(), pick(range(2, 12))
        user = pick([f"Chia đều {said} cho {n} người thì mỗi người bao nhiêu?", f"{said} chia {n} bằng mấy", f"Hoá đơn {said}, {n} người chia nhau, mỗi người trả bao nhiêu?"])
        expr, result = f"{value} / {n}", value / n
        reply = f"Mỗi người {vn(round(result))} đồng." if "người" in user else f"{said} chia {n} bằng {vn(result)}."
    elif roll < 0.65:
        (said, value), n = money(), pick(range(2, 36))
        user = pick([f"Mỗi tháng tiết kiệm {said}, sau {n} tháng được bao nhiêu?", f"{said} nhân {n} là bao nhiêu", f"Lương {said} một tháng thì {n} tháng là bao nhiêu tiền?"])
        expr, result = f"{value} * {n}", value * n
        reply = f"Tổng cộng là {vn(result)} đồng."
    elif roll < 0.85:
        nums = [round(rng.uniform(1, 500), pick([0, 0, 1])) for _ in range(pick([3, 4]))]
        nums = [int(x) if x == int(x) else x for x in nums]
        said = ", ".join(str(x).replace(".", ",") for x in nums)
        if rng.random() < 0.5:
            user = pick([f"Tính trung bình cộng của {said}", f"Trung bình của các số {said} là bao nhiêu?"])
            expr, result = f"({' + '.join(map(str, nums))}) / {len(nums)}", sum(nums) / len(nums)
            reply = f"Trung bình cộng là {vn(round(result, 2))}."
        else:
            user = pick([f"Cộng giúp mình: {said}", f"Tổng của {said} là mấy?"])
            expr, result = " + ".join(map(str, nums)), sum(nums)
            reply = f"Tổng là {vn(round(result, 2))}."
    else:
        a, b, c = pick(range(12, 999)), pick(range(3, 99)), pick(range(2, 50))
        user, expr, result = pick([(f"{a} * {b} - {c} = ?", f"{a} * {b} - {c}", a * b - c), (f"({a} + {b}) × {c} bằng bao nhiêu", f"({a} + {b}) * {c}", (a + b) * c), (f"What is {a} times {b}?", f"{a} * {b}", a * b), (f"{a} mũ 2 cộng {b}", f"{a} ^ 2 + {b}", a * a + b)])
        reply = f"{a} times {b} is {result:,}." if user.startswith("What") else f"Kết quả là {vn(result)}."
    lang = "en" if user.startswith("What") else "vi"
    shown = int(result) if abs(result - round(result)) < 1e-9 else round(result, 6)
    return Turn(user if lang == "en" else casual(user), lang).call(("calculate", {"expression": expr}, {"expression": expr, "result": shown})).say(reply)


def g_chart() -> Turn:
    kind, title, labels, unit = pick(CHARTS)
    values = [round(rng.uniform(5, 200), pick([0, 0, 1])) for _ in labels]
    values = [int(v) if v == int(v) else v for v in values]
    if kind == "pie" and unit == "%":
        values = [40, 30, 20, 10][: len(labels)] if len(labels) == 4 else [50, 30, 20]
    pairs = ", ".join(f"{label} {str(v).replace('.', ',')}" for label, v in zip(labels, values))
    user = pick([f"Vẽ biểu đồ {CHART_WORD[kind]} {title.lower()}: {pairs}", f"{title}: {pairs}. Vẽ biểu đồ {CHART_WORD[kind]} giúp mình", f"Cho mình biểu đồ {CHART_WORD[kind]} về {title.lower()} ({pairs})"])
    args = {"type": kind, "title": title, "labels": labels, "values": values, **({"unit": unit} if rng.random() < 0.6 else {})}
    return Turn(casual(user)).call(("draw_chart", args, {"ok": True, "shown": kind, "points": len(labels)})).say(f"Đã vẽ biểu đồ {CHART_WORD[kind]} \"{title}\".")


def g_plain() -> Turn:
    user, reply = pick(PLAIN)
    lang = "en" if re.match(r"[A-Za-z ,!?':.]+$", user) and user not in ("ok",) else "vi"
    return Turn(user, lang).say(reply)


def g_web() -> Turn:
    user = pick(WEB)
    if re.match(r"[A-Za-z ,!?']+$", user):
        return Turn(user, "en").say(WEB_REPLY_EN)
    return Turn(casual(user)).say(pick(WEB_REPLY_VI))


# Weights lean toward the tools the stock model handles worst.
GENERATORS = [
    (g_save_note, 12), (g_set_reminder, 13), (g_search_docs, 10), (g_search_notes, 9), (g_add_task, 10), (g_complete_task, 6), (g_weekday_task, 3),
    (g_list_tasks, 3), (g_add_event, 6), (g_list_events, 4), (g_read_doc, 4), (g_read_skill, 2), (g_status, 3), (g_datetime, 3), (g_calculate, 7),
    (g_chart, 4), (g_plain, 6), (g_web, 4),
]


def fold(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", strip_accents(text).lower()).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--out", default=str(ROOT / "data" / "train.jsonl"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng.seed(args.seed)

    held_out = {fold(json.loads(line)["user"]) for line in (ROOT / "eval" / "eval_vi.jsonl").read_text().splitlines() if line.strip()}
    funcs, weights = zip(*GENERATORS)
    seen, rows, counts, tries = set(), [], {}, 0
    while len(rows) < args.count and tries < args.count * 40:
        tries += 1
        gen = rng.choices(funcs, weights)[0]
        turn = gen()
        key = fold(turn.user)
        # Prompts from small fixed pools may repeat a few times (their tool results differ); the rest must be new.
        limit = 6 if gen in (g_plain, g_web) else 4 if gen in (g_list_tasks, g_status, g_datetime, g_read_skill, g_read_doc) else 1
        if key in held_out or counts.get(key, 0) >= limit:
            continue
        seen.add(key)
        counts[key] = counts.get(key, 0) + 1
        counts[gen.__name__] = counts.get(gen.__name__, 0) + 1
        rows.append(turn.build())
    Path(args.out).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(f"wrote {len(rows)} conversations to {args.out}")
    for func in funcs:
        print(f"  {func.__name__[2:]:<14} {counts.get(func.__name__, 0)}")


if __name__ == "__main__":
    main()
