"""Nhãn cảnh tiếng Việt phát thưa, có xét độ không chắc chắn, dành cho TTS của hệ điều hành.

Bộ đọc phát mô tả bằng tiếng Việt. Bộ trộn HRTF độc lập
tạo âm thanh chỉ hướng.
"""
from dataclasses import dataclass


NAMES = {'person':'người','car':'ô tô','bus':'xe buýt','truck':'xe tải',
         'motorcycle':'xe máy','bicycle':'xe đạp','dog':'chó','cat':'mèo',
         'chair':'ghế','traffic light':'đèn giao thông','bench':'ghế dài',
         'train':'tàu hỏa','bird':'chim','stop sign':'biển dừng',
         'laptop':'máy tính','bottle':'chai','cup':'cốc',
         'backpack':'ba lô','suitcase':'va li','handbag':'túi xách',
         'dining table':'bàn ăn','table':'bàn','couch':'ghế sô pha',
         'bed':'giường','potted plant':'chậu cây','toilet':'bồn cầu',
         'tv':'ti vi','refrigerator':'tủ lạnh','sink':'bồn rửa',
         'fire hydrant':'trụ cứu hỏa','parking meter':'đồng hồ đỗ xe',
         'fan':'quạt', 'shoe rack':'kệ giày', 'cabinet':'tủ', 'shelf':'kệ',
         'doorbell':'chuông cửa','electric kettle':'ấm đun nước điện',
         'vacuum cleaner':'máy hút bụi','washing machine':'máy giặt',
         'microwave':'lò vi sóng','oven':'lò nướng','toaster':'máy nướng bánh',
         'cell phone':'điện thoại','remote':'điều khiển','keyboard':'bàn phím',
         'mouse':'chuột máy tính','book':'sách','clock':'đồng hồ','vase':'lọ hoa',
         'scissors':'kéo','teddy bear':'gấu bông','hair drier':'máy sấy tóc',
         'toothbrush':'bàn chải','wine glass':'ly rượu','fork':'nĩa','knife':'dao',
         'spoon':'thìa','bowl':'bát','umbrella':'ô','tie':'cà vạt','boat':'thuyền',
         'airplane':'máy bay','horse':'ngựa','sheep':'cừu','cow':'bò','elephant':'voi',
         'bear':'gấu','zebra':'ngựa vằn','giraffe':'hươu cao cổ','frisbee':'đĩa bay',
         'skis':'ván trượt tuyết','snowboard':'ván trượt tuyết','sports ball':'quả bóng',
         'kite':'diều','baseball bat':'gậy bóng chày','baseball glove':'găng bóng chày',
         'skateboard':'ván trượt','surfboard':'ván lướt sóng','tennis racket':'vợt tennis',
         'banana':'chuối','apple':'táo','sandwich':'bánh mì kẹp','orange':'cam',
         'broccoli':'bông cải xanh','carrot':'cà rốt','hot dog':'bánh mì xúc xích',
         'pizza':'bánh pizza','donut':'bánh vòng','cake':'bánh ngọt',
         'unidentified object':'vật thể chưa xác định'}


def direction(azimuth):
    if azimuth < -12: return 'bên trái'
    if azimuth > 12: return 'bên phải'
    return 'phía trước'


def description(obj):
    label=NAMES.get(obj.class_name,obj.class_name)
    band=({'NEAR':'có vẻ gần','MID':'ở khoảng trung gian','FAR':'có vẻ xa'}.get(
        obj.distance_band,'chưa rõ khoảng cách')
        if getattr(obj,'relative_depth',None) is not None
        else 'chưa xác định được khoảng cách')
    # Dữ liệu khung bao và độ sâu tương đối KHÔNG phải khoảng cách vật lý đã biết.
    m=getattr(obj, "measurements", None)
    visible_size=""
    if m is not None:
        suffix={"SMALL_IN_IMAGE":"chiếm vùng nhỏ trong hình",
                "MEDIUM_IN_IMAGE":"chiếm vùng vừa trong hình",
                "LARGE_IN_IMAGE":"chiếm vùng lớn trong hình"}.get(m.image_footprint, "")
        visible_size=f", {suffix}" if suffix else ""
    return f'{label}, {direction(obj.azimuth_deg)}, {band}{visible_size}'


class AnnouncementPolicy:
    """Thông báo khi có thay đổi và nhắc lại theo chu kỳ đối với vật thể *đứng yên*.

    Không có cảnh báo không đồng nghĩa với an toàn. Có thể truyền dấu thời gian vào để kiểm tra kết quả xác định.
    """
    def __init__(self, near_repeat_s=6.0, mid_repeat_s=11.0, far_repeat_s=18.0):
        self.seen={}
        self.repeat_seconds={'NEAR':float(near_repeat_s), 'MID':float(mid_repeat_s),
                             'FAR':float(far_repeat_s)}

    def candidates(self, objects, now=None):
        import time
        if now is None: now=time.monotonic()
        live={o.track_id for o in objects}
        self.seen={k:v for k,v in self.seen.items() if k in live}
        out=[]
        order={'NEAR':0,'MID':1,'FAR':2}
        for obj in sorted(objects,key=lambda o:(order.get(o.distance_band,3),-o.confidence))[:3]:
            size_label=(obj.measurements.image_footprint
                        if getattr(obj, "measurements", None) is not None else None)
            signature=(obj.class_name,obj.distance_band,direction(obj.azimuth_deg),size_label)
            old=self.seen.get(obj.track_id)
            repeat_s=self.repeat_seconds.get(obj.distance_band,11.0)
            if old is None or old[0]!=signature or now-old[1]>=repeat_s:
                out.append((obj.track_id,description(obj)))
                self.seen[obj.track_id]=(signature,now)
        return out


@dataclass
class _IdentityPresence:
    first_sample_ns: int
    opened_at: float
    last_seen_at: float
    announced: bool = False


class ObjectSpeechPolicy:
    """Đọc tên một lớp mới đã ổn định một lần khi vật thể còn trong tầm nhìn."""

    def __init__(self, stable_s=.18, interval_s=3.0, rearm_s=4.0, fresh_s=4.5):
        self.stable_ns = int(stable_s * 1e9)
        self.interval_s = float(interval_s)
        self.rearm_s = float(rearm_s)
        self.fresh_s = float(fresh_s)
        self.presence = {}
        self.visible = {}
        self.last_announced_at = float("-inf")

    def observe(self, objects, now):
        self.presence = {
            label: state for label, state in self.presence.items()
            if now - state.last_seen_at < self.rearm_s
        }
        self.visible = {}
        for obj in objects:
            label = obj.class_name
            if label not in NAMES or label == 'unidentified object':
                continue
            best = self.visible.get(label)
            if best is None or obj.confidence > best.confidence:
                self.visible[label] = obj
        for label, obj in self.visible.items():
            state = self.presence.get(label)
            if state is None:
                state = self.presence[label] = _IdentityPresence(obj.last_seen_ns, now, now)
            elif not state.announced and now - state.last_seen_at > .35:
                # Giữ lại bằng chứng trong khoảng ngắn bộ nhận diện mất tín hiệu.
                state.first_sample_ns = obj.last_seen_ns
                state.opened_at = now
            state.last_seen_at = now

    def candidate(self, now):
        if now - self.last_announced_at < self.interval_s:
            return None
        eligible = []
        for label, obj in self.visible.items():
            state = self.presence[label]
            sample_delta = obj.last_seen_ns - state.first_sample_ns
            if (not state.announced and now - state.opened_at <= self.fresh_s
                    and 0 < sample_delta and sample_delta >= self.stable_ns):
                eligible.append((-state.opened_at, abs(obj.azimuth_deg), -obj.confidence, label))
        if not eligible:
            return None
        label = min(eligible)[-1]
        return label, NAMES[label].capitalize() + '.'

    def mark_announced(self, label, now):
        self.presence[label].announced = True
        self.last_announced_at = now


class AlertSpeechPolicy:
    """Đọc cảnh báo ngắn, ổn định và dùng chung thời gian chờ giữa các nguồn."""

    def __init__(self, cooldown_s=25.0, repeat_s=90.0, stable_s=1.5,
                 obstruction_stable_s=0.25, obstruction_min_gap_s=2.0,
                 obstruction_repeat_s=15.0, front_only=False):
        self.front_only=bool(front_only)
        self.cooldown_s = float(cooldown_s)
        self.repeat_s = float(repeat_s)
        self.stable_s = float(stable_s)
        self.obstruction_stable_s=float(obstruction_stable_s)
        self.obstruction_min_gap_s=float(obstruction_min_gap_s)
        self.obstruction_repeat_s=float(obstruction_repeat_s)
        if min(self.cooldown_s,self.repeat_s,self.stable_s,
               self.obstruction_stable_s,self.obstruction_min_gap_s,
               self.obstruction_repeat_s)<0:
            raise ValueError("Khoảng thời gian đọc phải không âm.")
        self.pending_key = None
        self.pending_since = None
        self.last_announced_at = float("-inf")
        self.last_by_key = {}

    def candidate(self, assessment, health_state, now=None):
        import time

        if now is None:
            now = time.monotonic()
        if self.front_only:
            if (assessment.status != "POSSIBLE_OBSTRUCTION" or
                    assessment.direction != "FRONT" or health_state in
                    ("BOOT", "CAMERA_MISSING", "CAMERA_DARK", "CAMERA_SLOW")):
                self.pending_key, self.pending_since = None, None
                return None
            health_state="READY"
        failures = {"CAMERA_MISSING", "CAMERA_DARK", "CAMERA_SLOW",
                    "DETECTOR_STALE"}
        if health_state == "BOOT":
            key, phrase = None, None
        elif health_state == "DEPTH_STALE":
            key = ("depth_unavailable",)
            phrase = "Tín hiệu khoảng cách gián đoạn."
        elif health_state in failures or assessment.status == "PERCEPTION_UNAVAILABLE":
            key = ("unavailable",)
            phrase = "Tín hiệu nhận diện gián đoạn."
        elif assessment.status == "POSSIBLE_OBSTRUCTION":
            where = {"FRONT": "phía trước", "LEFT": "bên trái", "RIGHT": "bên phải"}
            place = where.get(assessment.direction, "gần máy quay")
            names = {"wall": "tường", "corner of wall": "góc tường",
                     "door": "cửa", "glass door": "cửa kính", "staircase": "cầu thang",
                     "step": "bậc thềm", "pole": "cột", "bollard": "trụ chắn"}
            kind = names.get(assessment.label, NAMES.get(assessment.label, "vật cản"))
            key = ("obstruction", assessment.direction, kind)
            phrase = f"Có thể có {kind} {place}."
        else:
            key, phrase = None, None

        if key != self.pending_key:
            previous_key=self.pending_key
            if previous_key is not None and previous_key[0]=="obstruction":
                self.last_by_key.pop(previous_key,None)
            self.pending_key, self.pending_since = key, now
        if key is None:
            return None
        obstruction=key[0]=="obstruction"
        hold=(self.obstruction_stable_s if obstruction else
              max(3.0,self.stable_s) if key[0] in ("unavailable","depth_unavailable") else
              self.stable_s)
        min_gap=self.obstruction_min_gap_s if obstruction else self.cooldown_s
        if now-self.pending_since<hold or now-self.last_announced_at<min_gap:
            return None
        repeat=self.obstruction_repeat_s if obstruction else self.repeat_s
        if now-self.last_by_key.get(key,float("-inf"))<repeat:
            return None
        self.last_announced_at = now
        self.last_by_key[key] = now
        return phrase


class CorridorSpeechPolicy:
    """Thưa lần thông báo giả thuyết hai tường song song còn tồn tại, có dung sai mất tín hiệu."""
    def __init__(self, stable_s=1.5, repeat_s=60.0, dropout_s=2.5):
        self.stable_s=float(stable_s)
        self.repeat_s=float(repeat_s)
        self.dropout_s=float(dropout_s)
        self.first_seen=None
        self.last_seen=None
        self.last_spoken=float('-inf')

    def candidate(self, present, now, semantic_walls=False):
        now=float(now)
        if present:
            if self.first_seen is None:
                self.first_seen=now
            self.last_seen=now
        elif self.last_seen is None or now-self.last_seen>self.dropout_s:
            self.first_seen=None
            self.last_seen=None
            self.last_spoken=float('-inf')
            return None
        if (self.first_seen is None or now-self.first_seen<self.stable_s or
                now-self.last_spoken<self.repeat_s):
            return None
        self.last_spoken=now
        sides=('Hai bên có vẻ là tường' if semantic_walls
               else 'Hai bên có vẻ có bề mặt gần')
        return (f'{sides}; lối đi có thể hẹp. '
                'Chưa đo được bề rộng, hãy đi chậm và kiểm tra bằng gậy.')
