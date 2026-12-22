"""Convert the TCM-HerbDB monographs to numeric symptom/medicine matching features."""
from pathlib import Path
from collections import Counter
import csv
import re
import numpy as np

root = Path(__file__).resolve().parent
data = root/'data'
def vocab(file,key):
    with (data/file).open(encoding='utf-8-sig') as f:
        return [r[key] for r in csv.DictReader(f)]
herbs = vocab('items.csv','herb_name')
symptoms = vocab('symptoms.csv','symptom_name')
# Retrieval aliases are attached to symptom names only and do not specify any recommended herbs.
groups = '''
腹泻 泄泻 泻痢 下利 泄利
大便溏 便溏 便溏泄泻
心悸 心慌 惊悸 怔忡
胸闷 胸中窒闷 胸脘痞闷 胸闷不舒
食欲不振 纳差 食少 不思饮食 纳呆 食欲减退
头晕 头昏 眩晕 头目眩晕 头晕目眩
疲乏 乏力 倦怠 神疲 疲倦
四肢麻木 肢体麻木 手足麻木 麻木不仁
关节疼痛 关节痛 关节痹痛 风湿痹痛
不寐 失眠 眠差
多梦 失眠多梦 梦多
闭经 经闭 月经闭止
大便秘结 便秘 大便秘结 大便不通
嗳气 噫气 嗳气吞酸
咳痰 痰多 咯痰 痰咳
小儿厌食 小儿食积 小儿不思饮食
胃痛 胃脘痛 胃脘疼痛
低热 低烧 低热不退
月经过多 经量过多 经血过多
四肢抽搐 抽搐 抽搦 肢体抽搐
疲乏无力 疲乏 倦怠乏力
哮鸣 哮喘 喘鸣
憋气 气憋 气促 呼吸困难
带状疱疹 蛇串疮 缠腰火丹
小便不利 排尿困难 小便不利
脱发 毛发脱落 发落
声音嘶哑 声嘶 音哑 失音
鼻衄 衄血 鼻出血 鼻衄
手足厥冷 四肢厥冷 肢冷
神昏 昏迷 神志昏迷
月经过少 经量过少 月经量少
口中生疮 口舌生疮 口疮
气喘 喘息 喘咳 咳喘
浮肿 水肿 水湿肿满
善忘 健忘 记忆力减退
半身不遂 偏瘫 半身不遂
须发早白 须发早白 须发早衰 白发
尿痛 小便涩痛 淋痛 尿道涩痛
腰膝无力 腰膝酸软 腰膝痿软
小儿腹泻 小儿泄泻
惊厥 急惊 急惊风
慢惊 慢惊风
舌苔白腻 苔白腻
脱肛 肛门脱垂
气短 短气 少气
口渴 烦渴 消渴
咽喉痛 咽痛 咽喉肿痛
善恐 惊恐 易惊
心烦 烦心 烦躁
消瘦 羸瘦 形体消瘦
发黄 黄疸 身目发黄
乳汁不行 乳少 乳汁不下
大便下血 便血 大便出血
吐血 呕血
'''.strip().splitlines()
alias={s:{s} for s in symptoms}
for line in groups:
    words=set(line.split())
    for key in words & alias.keys():
        alias[key].update(words)
files={}
herb=None
reading=False
header=re.compile(r'^([\u3400-\u9fff]{1,12})\s*[A-Za-zÀ-ž]')
for line in (root/'herb.txt').read_text(encoding='utf-8-sig').splitlines():
    m=header.match(line)
    if m and ('《' in line or len(line)<40) and len(line)<90:
        herb=m.group(1)
        reading=False
    elif line.startswith('附药') or line.startswith('【用法') or line.startswith('【使用') or line.startswith('【现代') or line.startswith('第') and '节' in line[:8]:
        reading=False
    elif line.startswith('【应用】') or line.startswith('【功效】') or line.startswith('【主治】'):
        reading=True
    elif line.startswith('【'):
        reading=False
    if reading and herb in herbs:
        files.setdefault(herb,[]).append(line.strip())
result=np.zeros((len(symptoms),len(herbs)),dtype=np.float32)
for j,herb in enumerate(herbs):
    lines=files.get(herb,[])
    for i,s in enumerate(symptoms):
        for line in lines:
            # Numbered subheadings express the principal indication, above the full-text match.
            heading=re.match(r'^\s*\d+[.．、]\s*([^，。；\s]{2,35})',line)
            for token in alias[s]:
                result[i,j]+=line.count(token)
                if heading and token in heading.group(1):
                    result[i,j]+=3
np.savez_compressed(root/'reference.npz',counts=result)
print('mapped herbs',len(files),'symptoms with edges',(result.sum(1)>0).sum(),'edges',(result>0).sum())


