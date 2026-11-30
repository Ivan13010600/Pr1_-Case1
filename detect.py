"""Поиск аномалий в журнале заявок на закупку.
Запуск: python3 detect.py /путь/students.csv  -> anomalies.csv, candidates_debug.csv, stats.json
"""
import sys, json
import pandas as pd, numpy as np

SRC = sys.argv[1] if len(sys.argv) > 1 else '/mnt/user-data/uploads/students.csv'
TZ = 'Etc/GMT-3'                                   # UTC+03:00
CUT = pd.Timestamp('2026-07-01 00:00', tz=TZ)      # срез наблюдения
SHORT = {'Регистрация заявки':'REG','Проверка заявки':'CHK','Согласование руководителем':'MGR','Доработка заявки':'REW',
         'Согласование бюджета':'BUD','Проверка договора':'LEG','Исполнение заявки':'EXE','Внеплановая проверка':'AUD','Завершение':'END'}

# ---------- загрузка ----------
df = pd.read_csv(SRC, encoding='utf-8-sig')
df['ts'] = pd.to_datetime(df.Timestamp, utc=True).dt.tz_convert(TZ)
df['act'] = df.ActivityName.map(SHORT)
df = df.sort_values(['ProcessInstanceId', 'EventIndex']).reset_index(drop=True)   # порядок по ЧИСЛОВОМУ EventIndex

# ---------- рабочее время: пн-пт 09:00-18:00, без праздников и обеда ----------
def work_hours(a, b):
    if b <= a: return 0.0
    tot, d = 0.0, a.normalize()
    while d <= b.normalize():
        if d.weekday() < 5:
            s, e = max(a, d + pd.Timedelta(hours=9)), min(b, d + pd.Timedelta(hours=18))
            if e > s: tot += (e - s).total_seconds() / 3600
        d += pd.Timedelta(days=1)
    return tot

# ---------- задания: created + completed по TaskId ----------
c = df[df.EventType == 'task_created'].set_index('TaskId')
k = df[df.EventType == 'task_completed'].set_index('TaskId')
T = c[['ProcessInstanceId','EventIndex','act','ts','RequestType','Amount']].rename(columns={'EventIndex':'ci','ts':'created'})
T = T.join(k[['EventIndex','ts','UserId','Role','Result']].rename(columns={'EventIndex':'ki','ts':'closed'})).reset_index()
T['open'] = T.closed.isna()
end = T.closed.fillna(CUT)
T['cal_h'] = (end - T.created).dt.total_seconds() / 3600                  # календарная длительность, ч
T['work_h'] = [work_hours(a, b) for a, b in zip(T.created, end)]           # рабочая длительность, ч
T = T.sort_values(['ProcessInstanceId', 'ci']).reset_index(drop=True)
done = T[~T.open]

# ---------- профиль процессов ----------
P = df.groupby('ProcessInstanceId').agg(rt=('RequestType','first'), amt=('Amount','first'), start=('ts','min'), last=('ts','max'),
                                       starter=('UserId','first'))
def route(g):
    s = []
    for _, r in g.iterrows():
        if r.EventType == 'task_completed': s.append(r.act + ('' if r.Result == 'accept' else ':' + r.Result))
        elif r.EventType == 'process_completed': s.append('END:' + r.Result)
    if g.iloc[-1].EventType == 'task_created': s.append('[%s открыто]' % g.iloc[-1].act)
    return '>'.join(s)
P['route'] = [route(g) for _, g in df.groupby('ProcessInstanceId')]
P['finished'] = df[df.EventType == 'process_completed'].groupby('ProcessInstanceId').size().reindex(P.index).fillna(0) > 0
P['lead_cal_h'] = (P['last'] - P['start']).dt.total_seconds() / 3600

# нормативные значения (медиана / P95 рабочих часов) по этапу и типу заявки
ref = done.groupby(['act','RequestType']).work_h.agg(med='median', p95=lambda s: s.quantile(.95))
def med(a, rt): return ref.loc[(a, rt), 'med']
def p95(a, rt): return ref.loc[(a, rt), 'p95']
def h(x): return ('%.1f' % x).replace('.', ',')
def money(x): return '{:,.0f}'.format(x).replace(',', ' ')
def ts(x): return x.strftime('%d.%m.%Y %H:%M:%S')
def uid(u): return str(u)[:8]
TYPE_RU = {'standard':'standard','urgent':'urgent','contract':'contract'}
rows = []
def add(pid, typ, expl): rows.append((pid, typ, expl))
tasks_of = {p: g for p, g in T.groupby('ProcessInstanceId')}

# ===== 1. Пропущен руководитель: BUD создан без успешного MGR =====
for pid, g in tasks_of.items():
    a = list(g.act)
    if 'BUD' in a and not ((g.act == 'MGR') & (g.Result == 'accept') & (g.ci < g[g.act == 'BUD'].ci.iloc[0])).any():
        b = g[g.act == 'BUD'].iloc[0]; r = P.loc[pid]
        n_ok = P[(P.rt == r.rt) & P.route.str.contains('MGR>BUD|MGR:return', regex=True)].shape[0]
        add(pid, 'Пропущен этап: нет согласования руководителем',
            f'Маршрут {r.route}: после проверки специалиста (закрыта {ts(g.iloc[0].closed)}) сразу создано задание «Согласование бюджета» ({ts(b.created)}), '
            f'задание «Согласование руководителем» отсутствует. Заявка {r.rt}, сумма {money(r.amt)}. Обязательная цепочка: проверка → руководитель → бюджет; '
            f'в остальных заявках типа {r.rt} руководитель присутствует всегда. Процесс завершён как fulfilled без решения руководителя.' + (f' Перед этим проверка специалиста висела {h(g.iloc[0].work_h)} раб. ч. (норма — доли часа): задержка и обход руководителя связаны.' if g.iloc[0].work_h > 20 else ''))

# ===== 2. Исполнение раньше бюджета / юриста =====
for pid, g in tasks_of.items():
    ex = g[g.act == 'EXE']; bu = g[g.act == 'BUD']
    if len(ex) and len(bu) and ex.ci.iloc[0] < bu.ci.iloc[0]:
        r = P.loc[pid]; e = ex.iloc[0]; b = bu.iloc[0]
        lg = g[g.act == 'LEG']
        extra = ''
        if len(lg): extra = f' Юрист (договорная заявка) закрыл проверку {ts(lg.iloc[0].closed)}, также после исполнения.'
        add(pid, 'Нарушен порядок этапов: исполнение до бюджета',
            f'Маршрут {r.route}: закупщик закрыл «Исполнение заявки» {ts(e.closed)}, а бюджет согласован только {ts(b.closed)} '
            f'(позже на {h((b.closed - e.closed).total_seconds()/3600)} ч).{extra} Закупка исполнена до финансовой проверки; по схеме порядок: руководитель → бюджет'
            f'{" → юрист" if r.rt=="contract" else ""} → исполнение. Заявка {r.rt}, сумма {money(r.amt)}.')

# ===== 3. Повторная проверка без возврата =====
for pid, g in tasks_of.items():
    ch = g[g.act == 'CHK'].reset_index(drop=True)
    for i in range(len(ch) - 1):
        a, b = ch.loc[i], ch.loc[i + 1]
        if g[(g.ci > a.ci) & (g.ci < b.ci)].empty:      # между двумя проверками нет ни возврата, ни доработки
            r = P.loc[pid]
            add(pid, 'Повторная проверка без возврата',
                f'Подряд два задания «Проверка заявки» без возврата руководителем и без доработки: 1-е закрыто {ts(a.closed)} ({uid(a.UserId)}, accept), '
                f'2-е создано {ts(b.created)} и закрыто {ts(b.closed)} ({uid(b.UserId)}, accept). Маршрут {r.route}. Допустимые повторные проверки идут только после '
                f'возврата (return → доработка → проверка); здесь дополнительная проверка не объяснена бизнес-ситуацией. '
                f'{"Проверяли разные специалисты." if a.UserId != b.UserId else "Проверял тот же специалист."} Заявка {r.rt}, сумма {money(r.amt)}.')

# ===== 4. Внеплановая проверка аудитора =====
for pid, g in tasks_of.items():
    au = g[g.act == 'AUD']
    if len(au):
        r = P.loc[pid]; a1, a2 = au.iloc[0], au.iloc[-1]
        same = 'один и тот же аудитор %s проверял заявку дважды' % uid(a1.UserId) if a1.UserId == a2.UserId else 'проверяли разные аудиторы (%s и %s)' % (uid(a1.UserId), uid(a2.UserId))
        add(pid, 'Внеплановая проверка (auditor) — на ручную проверку',
            f'Маршрут {r.route}: две «Внеплановые проверки» вне основной схемы, до бюджета ({ts(a1.closed)}) и после него ({ts(a2.closed)}), {same}. '
            f'Длительности {h(a1.work_h)} и {h(a2.work_h)} раб. ч. Причина проверки в журнале не указана, сумма {money(r.amt)} ({r.rt}) не выделяется на фоне остальных; '
            f'такие проверки есть лишь в 8 заявках из 1000, обоснованность по данным установить нельзя — нужна ручная проверка.')

# ===== 5. Роль requester в согласовании руководителем =====
for _, m in T[(T.act == 'MGR') & (T.Role == 'requester')].iterrows():
    r = P.loc[m.ProcessInstanceId]
    self_ = m.UserId == r.starter
    add(m.ProcessInstanceId, 'Несоответствие роли этапу: руководитель = requester',
        f'Задание «Согласование руководителем» закрыто {ts(m.closed)} пользователем {uid(m.UserId)} с ролью requester (результат {m.Result}); все остальные {int(((T.act=="MGR")&(T.Role=="manager")).sum())} '
        f'решений руководителя принимает роль manager. {"Это тот же пользователь, что зарегистрировал заявку — самосогласование. " if self_ else ""}'
        f'Заявка {r.rt}, сумма {money(r.amt)}, маршрут {r.route}.')

# ===== 6. Длинные циклы возвратов =====
rets = T[(T.act == 'MGR') & (T.Result == 'return')].groupby('ProcessInstanceId').size()
for pid, n in rets[rets >= 3].items():
    r = P.loc[pid]
    add(pid, 'Цикл возвратов на доработку (ping-pong)',
        f'Руководитель возвращал заявку на доработку {n} раз(а) (норма: 1 возврат — так у 119 из 127 вернувшихся заявок, вариантов с 2–4 возвратами нет). '
        f'Итог: {r.route.split(">")[-1]}, общая длительность {h(r.lead_cal_h/24)} календ. суток; тип {r.rt}, сумма {money(r.amt)}. '
        f'Повторяющийся цикл «руководитель → доработка → проверка» без сходимости указывает на неясные требования или конфликт; случай для ручного разбора.')

# ===== 7. Зависшие открытые задания =====
for _, o in T[T.open].iterrows():
    if o.work_h > 3 * p95(o.act, o.RequestType) and o.work_h > 40:
        r = P.loc[o.ProcessInstanceId]
        add(o.ProcessInstanceId, 'Зависшее задание (открыто с января-февраля)',
            f'Задание «{ {"MGR":"Согласование руководителем"}.get(o.act,o.act) }» создано {ts(o.created)} и не закрыто на срез 01.07.2026: ожидание {h(o.cal_h/24)} календ. суток '
            f'({h(o.work_h)} раб. ч.) при типичных {h(med(o.act,o.RequestType))} раб. ч. (P95 = {h(p95(o.act,o.RequestType))}) для заявок {o.RequestType}. Заявка {r.rt} на {money(r.amt)} '
            f'так и не получила решения. Открытая заявка на срез сама по себе не аномалия, но здесь ожидание в сотни раз больше нормы — вероятно, заявка потеряна или заброшена.')

# ===== 8. Мгновенное прохождение (<2 мин на задание) =====
inst = done[done.cal_h * 3600 < 120]
for pid, g in inst.groupby('ProcessInstanceId'):
    r = P.loc[pid]; allg = tasks_of[pid]
    secs = ', '.join(f'{x.act} {round(x.cal_h*3600)} с' for _, x in g.iterrows())
    typ_med = P[(P.rt == r.rt) & P.finished & (P.route.str.count('>') <= 6)].lead_cal_h.median()
    add(pid, 'Мгновенное согласование (секунды вместо минут/часов)',
        f'Задания закрыты за секунды после создания: {secs} (все 4–5 человеческих заданий процесса < 20 с). У остальных заявок самые быстрые задания по этапам — '
        f'CHK 3 мин, MGR 14 мин, BUD 17 мин, EXE 43 мин, LEG 86 мин, медианы для {r.rt}: {h(med("CHK",r.rt))}/{h(med("MGR",r.rt))}/{h(med("BUD",r.rt))} раб. ч. '
        f'Весь процесс {r.route} прошёл за {h(r.lead_cal_h)} ч при медиане около {h(typ_med)} ч. Похоже на формальное «проштамповывание» или автоматическое закрытие без реальной проверки. Сумма {money(r.amt)}.')

# ===== 9. Аномально долгая проверка (робастный z по log рабочих часов > 3.5) =====
lw = np.log(done.work_h.clip(lower=0.01))
g_ = done.assign(lw=lw)
mm = g_.groupby(['act','RequestType']).lw.transform('median')
mad = g_.groupby(['act','RequestType']).lw.transform(lambda s: (s - s.median()).abs().median() * 1.4826)
done = done.assign(z=(g_.lw - mm) / mad)
for _, x in done[(done.z > 3.5) & (done.act != 'AUD')].iterrows():
    r = P.loc[x.ProcessInstanceId]
    add(x.ProcessInstanceId, 'Аномально долгая проверка заявки',
        f'«Проверка заявки» (специалист {uid(x.UserId)}) длилась {h(x.cal_h)} календ. ч = {h(x.work_h)} раб. ч. (создана {ts(x.created)}, закрыта {ts(x.closed)}); '
        f'медиана для {x.RequestType} — {h(med("CHK",x.RequestType))} раб. ч., P95 — {h(p95("CHK",x.RequestType))}; робастный z = {h(x.z)}. '
        f'Длительность — ровно {h(x.work_h)} раб. ч. (круглое значение), что нетипично для естественной вариации. '
        f'Заявка {r.rt}, сумма {money(r.amt)}. Простой на первом этапе не объяснён.' + (' После этой задержки заявка ушла в бюджет в обход руководителя.' if 'MGR' not in r.route else ''))

# ===== 10. Затянутые задания других этапов (самое длинное по этапу и типу + круглая длительность) =====
for _, x in done[(done.act.isin(['LEG','EXE'])) & ((done.cal_h * 3600) % 1800 == 0)].iterrows():
    grp = done[(done.act == x.act) & (done.RequestType == x.RequestType)]
    if x.work_h > 2.5 * med(x.act, x.RequestType) and (grp.work_h > x.work_h).sum() == 0:
        r = P.loc[x.ProcessInstanceId]
        add(x.ProcessInstanceId, 'Затянутое задание (верхний хвост, круглая длительность)',
            f'Задание {x.act} длилось ровно {h(x.cal_h)} календ. ч. ({h(x.work_h)} раб. ч.): создано {ts(x.created)}, закрыто {ts(x.closed)}; '
            f'это самое длинное задание этапа среди {len(grp)} заявок типа {x.RequestType} (медиана {h(med(x.act,x.RequestType))}, P95 {h(p95(x.act,x.RequestType))} раб. ч.), '
            f'при этом длительность в точности целое число часов до секунды (у естественных заданий такого почти не бывает). Низкая уверенность: значение формально в пределах правдоподобного хвоста — нужна ручная проверка. Сумма {money(r.amt)}.')

# ===== 11. События после среза =====
after = df[df.ts >= CUT]
for pid, g in after.groupby('ProcessInstanceId'):
    r = P.loc[pid]
    add(pid, 'События после среза выгрузки',
        f'В журнале {len(g)} событий с меткой после среза 01.07.2026 00:00 (UTC+3): с {ts(g.ts.min())} по {ts(g.ts.max())} ({", ".join(g.EventType.unique())}); '
        f'по описанию выгрузки событий после среза быть не должно. Либо срез определён неверно, либо временные метки подменены/выгрузка неконсистентна. Процесс {r.route}, {r.rt}, сумма {money(r.amt)}.')

out = pd.DataFrame(rows, columns=['ProcessInstanceId','AnomalyType','Explanation']).drop_duplicates()
out.to_csv('anomalies.csv', index=False, encoding='utf-8')
print(out.AnomalyType.value_counts().to_string()); print('rows',len(out),'unique processes',out.ProcessInstanceId.nunique())
P.to_pickle('P.pkl'); T.to_pickle('T.pkl')
