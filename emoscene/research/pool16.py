"""v7.27.16 场景级计划：19 个视角各自的 run6 计划 → 同一场景同一情感一份计划（同一面墙只设计一次）。不读情感分，不改解码。
规则（内容无关）：去 remove（冻结几何删不掉东西）；去复述（与场景现有要素 difflib ≥ .85）；同方面按文本相近（difflib ≥ .6）聚类，
票数 = 提出它的不同视角数；每方面取票数最高的 Q 条，总数不超过 N；旧文本取代表项所在视角的那份。调用 pool(rs, cur)"""
import collections, difflib
NAME = {"light": "lighting", "color": "colors", "sky_weather_time": "sky, weather and time of day", "season_vegetation": "season and vegetation",
        "surface_condition": "surface condition", "decoration": "decorations", "atmosphere_effect": "visual effects", "prop": "small objects",
        "material_appearance": "surface material", "surface_texture": "surface texture or pattern"}
ASP = list(NAME); HEAD = "Edit Picture 1. Keep the place, layout, buildings, terrain, people and camera viewpoint exactly the same."; TAIL = "Everything else stays as it is. The result is a realistic photograph."
Q, N = 2, 6
QL, NL, GLOBAL_ASP = 3, 5, {'light', 'color'}   # 指令_局部：去掉本质上作用于全幅的光、色两方面，局部方面每方面至多 3 条、共至多 5 条
sim = lambda a, b: difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def line(it):
    if it['方面'] in ASP[8:] and ':' in it['文本']:
        tg, v = (x.strip() for x in it['文本'].split(':', 1)); return f'- {NAME[it["方面"]]} of the {tg}: make it "{v}" (same shape and position)'
    if it['动作'] == 'replace':
        return f'- {NAME[it["方面"]]}: change ' + ' and '.join(f'"{o}"' for o in it['旧']) + f' to "{it["文本"]}"'
    return f'- {NAME[it["方面"]]}: add "{it["文本"]}"'


def instruction(items):
    return '\n'.join([HEAD, 'Make only these changes:'] + [line(i) for i in items] + [TAIL])


def pool(rs, cur):
    dropped = collections.Counter(); cl = []
    for r in rs:
        for it in r['项']:
            if it['动作'] == 'remove':
                dropped['remove'] += 1; continue
            if any(sim(it['文本'], c) >= .85 for c in cur):
                dropped['复述'] += 1; continue
            c = next((c for c in cl if c['方面'] == it['方面'] and sim(c['文本'], it['文本']) >= .6), None)
            if c is None:
                c = dict(方面=it['方面'], 文本=it['文本'], 变体=collections.Counter(), 视角=set(), 例=collections.defaultdict(list)); cl.append(c)
            c['变体'][it['文本']] += 1; c['视角'].add(r['view']); c['例'][it['文本']].append(it)
    sel = []
    for a in ASP:
        g = sorted([c for c in cl if c['方面'] == a], key=lambda c: (-len(c['视角']), c['文本']))[:Q]
        for c in g:
            t = c['变体'].most_common(1)[0][0]; it = c['例'][t][0]
            sel.append(dict(it, 票=len(c['视角']), 聚类条数=sum(c['变体'].values())))
    sel = sorted(sel, key=lambda x: (-x['票'], ASP.index(x['方面'])))[:N]
    loc = sorted([dict(c['例'][c['变体'].most_common(1)[0][0]][0], 票=len(c['视角']), 聚类条数=sum(c['变体'].values())) for c in cl if c['方面'] not in GLOBAL_ASP], key=lambda x: (-x['票'], ASP.index(x['方面'])))
    per = collections.Counter(); pick = []
    for x in loc:
        if per[x['方面']] < QL and len(pick) < NL:
            per[x['方面']] += 1; pick.append(x)
    return sorted(sel, key=lambda x: ASP.index(x['方面'])), dict(dropped), len(cl), sorted(pick, key=lambda x: ASP.index(x['方面']))
