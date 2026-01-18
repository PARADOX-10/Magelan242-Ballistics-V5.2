import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import math

# --- 1. КОНФІГУРАЦІЯ ---
st.set_page_config(page_title="Magelan242 Ballistics V5.2", layout="centered", initial_sidebar_state="collapsed")

# --- 2. БАЗА ДАНИХ КУЛЬ ---
BULLET_DB = {
    "Custom (Ручне введення)": None,
    ".223 Sierra TMK 77gr": [0.224, 77, 0.200, "G7"],
    ".223 Hornady BTHP 75gr": [0.224, 75, 0.183, "G7"],
    "6.5 CM ELD-M 140gr": [0.264, 140, 0.326, "G7"],
    "6.5 CM Scenar-L 136gr": [0.264, 136, 0.274, "G7"],
    "6.5 CM Berger 140gr": [0.264, 140, 0.311, "G7"],
    ".308 Lapua 167gr": [0.308, 167, 0.216, "G7"],
    ".308 ELD-M 178gr": [0.308, 178, 0.275, "G7"],
    ".308 SMK 175gr": [0.308, 175, 0.243, "G7"],
    ".300 WM Berger 215gr": [0.308, 215, 0.354, "G7"],
    ".338 LM Lapua 300gr": [0.338, 300, 0.368, "G7"],
    ".338 LM ELD-M 285gr": [0.338, 285, 0.407, "G7"],
    ".50 BMG A-MAX 750gr": [0.510, 750, 0.511, "G7"]
}

# --- 3. СТИЛІЗАЦІЯ (MOBILE OPTIMIZED) ---
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Roboto+Mono:wght@400;700&display=swap');
        .stApp { background-color: #050505; font-family: 'Roboto Mono', monospace; color: #e0e0e0; }

        .header-container { 
            border-bottom: 2px solid #00ff41; padding: 10px 0; margin-bottom: 15px; 
            display: flex; align-items: center; justify_content: center; gap: 10px;
        }
        .header-title { font-size: 1.2rem; font-weight: bold; color: #fff; }

        .hud-grid {
            display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 20px;
        }
        .hud-card { 
            background: #111; border: 1px solid #333; border-top: 3px solid #00ff41; 
            border-radius: 8px; padding: 10px; text-align: center; 
        }
        .hud-label { color: #888; font-size: 0.65rem; text-transform: uppercase; margin-bottom: 2px; }
        .hud-value { color: #fff; font-size: 1.4rem; font-weight: 700; line-height: 1.2; }
        .hud-sub { color: #00ff41; font-size: 0.7rem; }

        .stTabs [data-baseweb="tab-list"] { gap: 5px; }
        .stTabs [data-baseweb="tab"] { height: 45px; padding: 0 10px; background-color: #111; color: #fff; border-radius: 4px; font-size: 0.8rem;}
        .stTabs [aria-selected="true"] { background-color: #00ff41 !important; color: #000 !important; font-weight: bold;}

        header {visibility: hidden;} footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)


# --- 4. ENGINE RK4 (MAX PRECISION) ---
def get_derivatives(state, p):
    _, _, _, vx, vy, vz = state
    G, OMEGA_E = 9.80665, 7.292115e-5
    v_rel_x, v_rel_y, v_rel_z = vx + p['w_long'], vy, vz + p['w_cross']
    v_total_rel = math.sqrt(v_rel_x ** 2 + v_rel_y ** 2 + v_rel_z ** 2)
    mach = v_total_rel / p['c_speed']
    if p['model'] == "G7":
        cd = 0.22 + 0.12 / (mach ** 1.5 + 0.1) if mach > 1 else 0.45 / (mach + 0.5)
    else:
        cd = 0.42 + 0.1 / (mach ** 2 + 0.1) if mach > 1 else 0.55
    accel_drag = (0.5 * p['rho_rel'] * v_total_rel ** 2 * cd * (1.0 / p['bc_eff'])) * 0.00105
    cor_y = 2 * OMEGA_E * vx * math.cos(p['lat_rad']) * math.sin(p['az_rad'])
    cor_z = 2 * OMEGA_E * (vy * math.cos(p['lat_rad']) * math.cos(p['az_rad']) - vx * math.sin(p['lat_rad']))
    dvx = -(accel_drag * (v_rel_x / v_total_rel))
    dvy = -(accel_drag * (v_rel_y / v_total_rel)) - G + cor_y
    dvz = -(accel_drag * (v_rel_z / v_total_rel)) + cor_z
    return np.array([vx, vy, vz, dvx, dvy, dvz])


def run_simulation(p):
    DT = 0.0015
    ref_w = 175.0
    v0_eff = p['v0'] * math.sqrt(ref_w / p['weight_gr']) + (p['temp'] - 15) * p['t_coeff']
    bc_eff = p['bc'] * (p['weight_gr'] / ref_w)
    tk = p['temp'] + 273.15
    svp = 6.112 * math.exp((17.67 * p['temp']) / (p['temp'] + 243.5))
    pv = svp * (p['humid'] / 100.0)
    rho = ((p['pressure'] - pv) * 100 / (287.05 * tk)) + (pv * 100 / (461.5 * tk))
    p_phys = {
        'rho_rel': rho / 1.225, 'c_speed': 331.3 * math.sqrt(tk / 273.15),
        'bc_eff': bc_eff, 'model': p['model'],
        'lat_rad': math.radians(p['latitude']), 'az_rad': math.radians(p['azimuth']),
        'w_long': p['w_speed'] * math.cos(math.radians(p['w_dir'] * 30)),
        'w_cross': p['w_speed'] * math.sin(math.radians(p['w_dir'] * 30))
    }
    s_g = (30 * p['weight_gr']) / ((p['twist'] ** 2) * (p['caliber'] ** 3) * (v0_eff / 600))
    t_dir = 1 if p['twist_dir'] == "Right" else -1
    angle_zero = math.atan((0.5 * 9.80665 * (p['zero_dist'] / v0_eff) ** 2 + p['sh'] / 100) / p['zero_dist'])
    state = np.array([0.0, -p['sh'] / 100, 0.0, v0_eff * math.cos(angle_zero), v0_eff * math.sin(angle_zero), 0.0])
    t, dist, results, step_check = 0.0, 0.0, [], 0

    while dist <= p['max_dist'] + 5:
        k1 = get_derivatives(state, p_phys)
        k2 = get_derivatives(state + k1 * DT / 2, p_phys)
        k3 = get_derivatives(state + k2 * DT / 2, p_phys)
        k4 = get_derivatives(state + k3 * DT, p_phys)
        state += (k1 + 2 * k2 + 2 * k3 + k4) * DT / 6
        t += DT;
        dist = state[0]

        if dist >= step_check:
            v_curr = math.sqrt(state[3] ** 2 + state[4] ** 2 + state[5] ** 2)
            s_drift = -1 * (0.06 * (dist / 100) ** 2 * t_dir) / s_g
            aero_jump = (p_phys['w_cross'] * 0.002 * t_dir * dist / 100)
            y_f, z_f = state[1] + aero_jump, state[2] + s_drift
            mv, mh = (y_f * 100) / (dist / 10) if dist > 0 else 0, (z_f * 100) / (dist / 10) if dist > 0 else 0
            results.append({"Dist": int(dist), "V": int(v_curr), "Mach": round(v_curr / p_phys['c_speed'], 2),
                            "Drop": y_f * 100, "MRAD_V": mv, "MRAD_H": mh, "Sg": round(s_g, 2)})
            step_check += 20
    return pd.DataFrame(results)


# --- 5. SOLVER TRUING ---
def solve_truing(target_dist, real_drop, var_name, current_params, unit):
    p_copy = current_params.copy()
    p_copy['max_dist'] = target_dist + 10
    current_val = p_copy[var_name]
    min_val, max_val = current_val * 0.7, current_val * 1.3
    real_drop_mrad = real_drop / 3.4377 if "MOA" in unit else real_drop

    for _ in range(12):
        mid_val = (min_val + max_val) / 2
        p_copy[var_name] = mid_val
        df = run_simulation(p_copy)
        row = df.iloc[(df['Dist'] - target_dist).abs().argsort()[:1]]
        if row['MRAD_V'].values[0] < real_drop_mrad:
            max_val = mid_val
        else:
            min_val = mid_val
    return mid_val


# --- 6. VISUALS (RETICLE ENGINE) ---
def draw_reticle_mobile(mrad_v, mrad_h, unit, reticle_type, wez=None):
    limit = 12 if "MRAD" in unit else 40
    step = 1 if "MRAD" in unit else 5  # Крок сітки
    fig = go.Figure()

    # --- Зона WEZ ---
    if wez:
        fig.add_trace(go.Scatter(x=[-wez['h_min'], -wez['h_max'], -wez['h_max'], -wez['h_min']],
                                 y=[wez['v_min'], wez['v_min'], wez['v_max'], wez['v_max']],
                                 fill="toself", fillcolor="rgba(255, 50, 50, 0.25)", line=dict(width=0)))

    # --- Генерація сітки ---
    if reticle_type == "Crosshair (Перехрестя)":
        # Прості лінії
        fig.add_shape(type="line", x0=-limit, y0=0, x1=limit, y1=0, line=dict(color="rgba(255,255,255,0.4)", width=1))
        fig.add_shape(type="line", x0=0, y0=-limit, x1=0, y1=limit, line=dict(color="rgba(255,255,255,0.4)", width=1))

    elif reticle_type == "Mil-Dot (Класика)":
        # Лінії
        fig.add_shape(type="line", x0=-limit, y0=0, x1=limit, y1=0, line=dict(color="rgba(255,255,255,0.2)", width=1))
        fig.add_shape(type="line", x0=0, y0=-limit, x1=0, y1=limit, line=dict(color="rgba(255,255,255,0.2)", width=1))
        # Точки
        dots_x, dots_y = [], []
        for i in range(-limit, limit + 1):
            if i != 0:
                dots_x.extend([i, 0])
                dots_y.extend([0, i])
        fig.add_trace(
            go.Scatter(x=dots_x, y=dots_y, mode='markers', marker=dict(color='rgba(255,255,255,0.6)', size=3)))

    elif reticle_type == "Christmas Tree (Ялинка)":
        # Основні осі
        fig.add_shape(type="line", x0=-limit, y0=0, x1=limit, y1=0, line=dict(color="rgba(255,255,255,0.3)", width=1))
        fig.add_shape(type="line", x0=0, y0=-limit, x1=0, y1=limit, line=dict(color="rgba(255,255,255,0.3)", width=1))

        # Генерація ялинки
        tree_x, tree_y = [], []
        for i in range(1, limit):
            # Горизонтальні рисочки на вертикальній осі
            fig.add_shape(type="line", x0=-0.2, y0=-i, x1=0.2, y1=-i, line=dict(color="rgba(255,255,255,0.5)", width=1))
            # Точки вітру (розширення до низу)
            width = i + 1  # Чим нижче, тим ширше
            for w in range(1, width):
                if w % 1 == 0:  # Тільки цілі
                    tree_x.extend([w, -w])
                    tree_y.extend([-i, -i])

        fig.add_trace(
            go.Scatter(x=tree_x, y=tree_y, mode='markers', marker=dict(color='rgba(255,255,255,0.4)', size=2)))

    # --- Точка влучання (POI) ---
    fig.add_trace(go.Scatter(x=[-mrad_h], y=[mrad_v], mode='markers',
                             marker=dict(color='#00ff41', size=18, symbol='circle-open', line=dict(width=3)),
                             name="POI"))

    fig.update_layout(template="plotly_dark", height=320, margin=dict(l=5, r=5, t=5, b=5),
                      xaxis=dict(range=[-limit, limit], showgrid=False, zeroline=False, showticklabels=False),
                      yaxis=dict(range=[-limit, limit], showgrid=False, zeroline=False, showticklabels=False),
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(20,20,20,0.8)')
    return fig


# --- 7. UI STRUCTURE ---
st.markdown(
    '<div class="header-container"><div style="font-size:1.5rem;">🌌</div><div class="header-title">Magelan242 ULTRA V5.2</div></div>',
    unsafe_allow_html=True)

t_calc, t_env, t_gun, t_wez, t_true = st.tabs(["🚀 ОБЧИСЛЕННЯ", "🌍 СЕРЕДОВИЩЕ", "🔫 ЗБРОЯ", "📊 WEZ", "🔧 КАЛІБРУВАННЯ"])

with t_env:
    c1, c2 = st.columns(2)
    temp = c1.number_input("T (°C)", -30, 50, 15)
    press = c2.number_input("P (hPa)", 800, 1150, 1013)
    hum = st.slider("Hum (%)", 0, 100, 50)
    st.markdown("---")
    w_s = st.slider("Вітер (м/с)", 0.0, 15.0, 0.0, step=0.1)
    w_d = st.slider("Напрям (год)", 1, 12, 12)
    with st.expander("Гео-дані"):
        lat = st.number_input("Широта", 0, 90, 50)
        az = st.number_input("Азимут", 0, 360, 90)

with t_gun:
    bullet_choice = st.selectbox("Куля", list(BULLET_DB.keys()))
    db = BULLET_DB[bullet_choice]
    c1, c2 = st.columns(2)
    v0 = c1.number_input("V0 (м/с)", 500, 1200, 893)
    weight = c2.number_input("Вага (gr)", 50, 750, db[1] if db else 195)
    bc = c1.number_input("BC G7", 0.1, 1.0, db[2] if db else 0.292, format="%.3f")
    cal = c2.number_input("Cal", 0.2, 0.51, db[0] if db else 0.308)
    with st.expander("Гвинтівка"):
        twist = st.number_input("Твіст", 6.0, 16.0, 11.0)
        sh = st.number_input("Висота", 3.0, 10.0, 5.0)
        zero = st.number_input("Нуль", 50, 300, 300)

with t_wez:
    st.caption("Аналіз похибок")
    err_w = st.slider("Похибка вітру (+/-)", 0.0, 4.0, 1.0)
    err_v = st.slider("SD V0 (+/-)", 0.0, 8.0, 2.0)

with t_true:
    st.caption("Калібрування")
    tr_dist = st.number_input("Дистанція (м)", 300, 1500, 900)
    tr_drop = st.number_input("Реальна поправка", 0.0, 30.0, 0.0)
    calc_true = st.button("Підігнати V0")

with t_calc:
    c_dist, c_unit = st.columns([2, 1])
    dist_target = c_dist.number_input("ДИСТАНЦІЯ (м)", 100, 3000, 900, step=50)
    unit = c_unit.selectbox("Од.", ["MRAD", "MOA"])
    # ВИБІР СІТКИ (НОВЕ)
    ret_type = st.selectbox("Тип сітки", ["Crosshair (Перехрестя)", "Mil-Dot (Класика)", "Christmas Tree (Ялинка)"])

    params = {'v0': v0, 'bc': bc, 'model': "G7", 'weight_gr': weight,
              'temp': temp, 'pressure': press, 'humid': hum,
              'latitude': lat if 'lat' in locals() else 50, 'azimuth': az if 'az' in locals() else 90,
              'w_speed': w_s, 'w_dir': w_d, 'angle': 0,
              'twist': twist if 'twist' in locals() else 10, 'twist_dir': "Right",
              'caliber': cal, 'zero_dist': zero if 'zero' in locals() else 100,
              'max_dist': dist_target, 'sh': sh if 'sh' in locals() else 5, 't_coeff': 0.1}

    # Обробка Truing
    if calc_true and tr_drop > 0:
        new_v0 = solve_truing(tr_dist, tr_drop, 'v0', params, unit)
        st.success(f"Нова V0: {new_v0:.1f} м/с")
        st.caption(f"Встановіть {new_v0:.1f} у вкладці GUN")

    if st.button("🔥 ОБЧИСЛИТИ", type="primary", use_container_width=True):
        try:
            # Main Run
            df = run_simulation(params)
            res = df.iloc[-1]

            # WEZ Run
            p_min = params.copy();
            p_min.update({'w_speed': max(0, w_s - err_w), 'v0': v0 - err_v})
            p_max = params.copy();
            p_max.update({'w_speed': w_s + err_w, 'v0': v0 + err_v})
            r_min, r_max = run_simulation(p_min).iloc[-1], run_simulation(p_max).iloc[-1]
            wez = {'v_min': min(r_min['MRAD_V'], r_max['MRAD_V']), 'v_max': max(r_min['MRAD_V'], r_max['MRAD_V']),
                   'h_min': min(r_min['MRAD_H'], r_max['MRAD_H']), 'h_max': max(r_min['MRAD_H'], r_max['MRAD_H'])}

            # Conversion
            is_moa = unit == "MOA"
            conv = 3.4377 if is_moa else 1.0
            click_val = 0.25 if is_moa else 0.1
            val_v, val_h = res['MRAD_V'] * conv, res['MRAD_H'] * conv

            # HUD
            st.markdown(f"""
                <div class="hud-grid">
                    <div class="hud-card">
                        <div class="hud-label">UP (Вертикаль)</div>
                        <div class="hud-value" style="color:#ffcc00">{"⬆" if val_v > 0 else "⬇"} {abs(val_v):.1f}</div>
                        <div class="hud-sub">{abs(val_v / click_val):.0f} кліків</div>
                    </div>
                    <div class="hud-card">
                        <div class="hud-label">WIND (Вітер)</div>
                        <div class="hud-value" style="color:#ffcc00">{"➡" if val_h > 0 else "⬅"} {abs(val_h):.1f}</div>
                        <div class="hud-sub">{abs(val_h / click_val):.0f} кліків</div>
                    </div>
                    <div class="hud-card"><div class="hud-label">V (м/с)</div><div class="hud-value">{res['V']}</div></div>
                    <div class="hud-card"><div class="hud-label">E (Дж)</div><div class="hud-value">{int(weight * res['V'] ** 2 / 450240 * 1.3558)}</div></div>
                </div>
            """, unsafe_allow_html=True)

            # Visuals
            t_ret, t_gr, t_tab = st.tabs(["СІТКА", "ГРАФІК", "ТАБЛИЦЯ"])

            with t_ret:
                # WEZ data for chart needs conversion if MOA
                wez_chart = wez.copy()
                if is_moa:
                    for k in wez_chart: wez_chart[k] *= 3.4377
                st.plotly_chart(draw_reticle_mobile(val_v, val_h, unit, ret_type, wez_chart),
                                use_container_width=True)  # Передаємо тип сітки
                st.caption(
                    f"Зона розсіювання: {abs(wez['v_max'] - wez['v_min']) * conv:.1f} x {abs(wez['h_max'] - wez['h_min']) * conv:.1f} {unit}")

            with t_gr:
                # Compensated Trajectory
                final_drop = df['Drop'].iloc[-1]
                slope = -final_drop / df['Dist'].iloc[-1] if df['Dist'].iloc[-1] > 0 else 0
                y_comp = df['Drop'] + (df['Dist'] * slope)

                fig_t = go.Figure()
                fig_t.add_trace(go.Scatter(x=df['Dist'], y=y_comp, line=dict(color='#00ff41', width=3), fill='tozeroy'))
                fig_t.add_trace(
                    go.Scatter(x=[df['Dist'].iloc[-1]], y=[0], mode='markers', marker=dict(color='yellow', size=8)))
                fig_t.update_layout(template="plotly_dark", height=300, margin=dict(l=0, r=0, t=10, b=10),
                                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(20,20,20,0.5)',
                                    xaxis_title="м", yaxis_title="см")
                st.plotly_chart(fig_t, use_container_width=True)

            with t_tab:
                st.dataframe(df[df['Dist'] % 50 == 0][['Dist', 'Drop', 'MRAD_V', 'V']], use_container_width=True,
                             hide_index=True)

        except Exception as e:
            st.error(f"Error: {e}")
