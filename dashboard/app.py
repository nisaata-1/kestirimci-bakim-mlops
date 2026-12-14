import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Kestirimci Bakım Paneli",
    page_icon="⚙️",
    layout="centered",
)

st.title("⚙️ Kestirimci Bakım (Predictive Maintenance) Paneli")
st.write("Makine sensör değerlerini girerek anlık arıza riski tahmini alın.")

# API Sağlık Durumu Kontrolü
with st.sidebar:
    st.header("Sistem Durumu")
    try:
        health_res = requests.get(f"{API_URL}/health", timeout=2)
        if health_res.status_code == 200:
            bilgi = health_res.json()
            st.success(f"API Aktif (v{bilgi.get('versiyon')})")
            st.caption(f"Model: `{bilgi.get('model')}` (@{bilgi.get('alias')})")
        else:
            st.error("API yanıt vermiyor.")
    except Exception:
        st.error("FastAPI sunucusuna ulaşılamadı!")

# Kullanıcı Giriş Formu
with st.form("tahmin_formu"):
    st.subheader("Sensör Ölçümleri")
    col1, col2 = st.columns(2)

    with col1:
        urun_tipi = st.selectbox("Ürün Kalite Tipi", options=["L", "M", "H"], index=1)
        hava_sicakligi = st.number_input("Hava Sıcaklığı [K]", min_value=250.1, max_value=349.9, value=298.1, step=0.1)
        islem_sicakligi = st.number_input("İşlem Sıcaklığı [K]", min_value=250.1, max_value=349.9, value=308.6, step=0.1)

    with col2:
        devir_hizi = st.number_input("Devir Hızı [rpm]", min_value=1, max_value=4999, value=1551, step=10)
        tork = st.number_input("Tork [Nm]", min_value=0.0, max_value=199.9, value=42.8, step=0.5)
        takim_asinmasi = st.number_input("Takım Aşınması [dk]", min_value=0, max_value=499, value=0, step=5)

    gonder = st.form_submit_button("Arıza Riskini Hesapla", use_container_width=True)

if gonder:
    veri = {
        "type": urun_tipi,
        "air_temperature": hava_sicakligi,
        "process_temperature": islem_sicakligi,
        "rotational_speed": int(devir_hizi),
        "torque": tork,
        "tool_wear": int(takim_asinmasi),
    }
    try:
        yanit = requests.post(f"{API_URL}/predict", json=veri, timeout=5)
        if yanit.status_code == 200:
            sonuc = yanit.json()
            st.divider()
            if sonuc["ariza_tahmini"] == 1:
                st.error(f"🚨 {sonuc['mesaj']}")
            else:
                st.success(f"✅ {sonuc['mesaj']}")

            c1, c2 = st.columns(2)
            c1.metric("Arıza Olasılığı", f"%{sonuc['ariza_olasiligi'] * 100:.2f}")
            c2.metric("Aktif Model Versiyonu", f"v{sonuc['model_versiyonu']}")
        else:
            st.warning(f"API Hatası ({yanit.status_code}): {yanit.text}")
    except Exception as e:
        st.error(f"Bağlantı hatası: {e}")