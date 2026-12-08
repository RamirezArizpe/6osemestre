import json
import random
import re
import sqlite3
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ==============================================================================
# 1. CONFIGURACIÓN DE PÁGINA Y SISTEMA VISUAL INSTITUCIONAL
# ==============================================================================
st.set_page_config(
    page_title="SIPC-AM | Planeación y Coordinación de Cuidados",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_INSTITUCIONAL = """
<style>
    :root {
        --color-principal: #153F32;
        --color-navegacion: #245C49;
        --color-datos: #38866B;
        --color-serie2: #70AD98;
        --color-serie3: #A7D4C2;
        --color-seleccion: #DFEEE7;
        --color-fondo: #F2F4F3;
        --color-neutro: #64748B;
        --color-advertencia: #D97706;
        --color-incidencia: #B54747;
    }
    .stApp {
        background-color: #F2F4F3;
        color: #1E293B;
        font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #153F32 !important;
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] * {
        color: #F8FAFC !important;
    }
    section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * {
        color: #153F32 !important;
    }
    .sipc-card {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .sipc-card-highlight {
        background-color: #DFEEE7;
        border: 1px solid #38866B;
        border-radius: 6px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .sipc-emergency {
        background-color: #FEF2F2;
        border: 2px solid #B54747;
        border-radius: 6px;
        padding: 1rem 1.25rem;
        color: #7F1D1D;
        margin-bottom: 1rem;
    }
    .sipc-kpi-label {
        font-size: 0.78rem;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.02em;
    }
    .sipc-kpi-value {
        font-size: 1.65rem;
        color: #153F32;
        font-weight: 700;
        line-height: 1.2;
        margin-top: 0.25rem;
    }
    .sipc-kpi-sub {
        font-size: 0.8rem;
        color: #38866B;
        margin-top: 0.25rem;
    }
    .sipc-meta-footer {
        font-size: 0.78rem;
        color: #475569;
        border-top: 1px solid #E2E8F0;
        padding-top: 0.5rem;
        margin-top: 0.5rem;
    }
    div.stButton > button {
        border-radius: 5px;
        font-weight: 600;
    }
</style>
"""
st.markdown(CSS_INSTITUCIONAL, unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datos"
DB_PATH = BASE_DIR / "sipc_am_operativa_demo.db"

# ==============================================================================
# 2. CAPA OPERATIVA (SQLITE AISLADA + MÁQUINA DE ESTADOS + BITÁCORA)
# ==============================================================================
ESTADOS_VALIDOS = [
    "pendiente",
    "en_revision",
    "programada",
    "asignada",
    "en_atencion",
    "resuelta",
    "cancelada",
]

TRANSICIONES_PERMITIDAS: Dict[str, List[str]] = {
    "pendiente": ["en_revision", "programada", "cancelada"],
    "en_revision": ["programada", "cancelada"],
    "programada": ["asignada", "cancelada"],
    "asignada": ["en_atencion", "programada", "cancelada"],
    "en_atencion": ["resuelta", "cancelada"],
    "resuelta": [],
    "cancelada": [],
}

PERSONAL_DEMO = [
    {
        "personal_id": "CUI_DEMO_01",
        "nombre": "Enf. Laura Méndez (DEMO)",
        "perfil": "Enfermería Geriátrica",
        "zona": "Iztapalapa",
        "turno": "Matutino (08:00 - 16:00)",
    },
    {
        "personal_id": "CUI_DEMO_02",
        "nombre": "Tec. Carlos Roldán (DEMO)",
        "perfil": "Cuidado Domiciliario Básico",
        "zona": "Iztapalapa",
        "turno": "Matutino (08:00 - 16:00)",
    },
    {
        "personal_id": "CUI_DEMO_03",
        "nombre": "Lic. Sofía Torres (DEMO)",
        "perfil": "Rehabilitación y Movilidad",
        "zona": "Coyoacán",
        "turno": "Vespertino (12:00 - 20:00)",
    },
]


def get_db_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_operativa_db() -> None:
    with get_db_conn() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS solicitudes_cuidado (
                folio TEXT PRIMARY KEY,
                usuario_id TEXT NOT NULL,
                usuario_nombre TEXT NOT NULL,
                zona TEXT NOT NULL,
                fecha_creacion TEXT NOT NULL,
                canal TEXT NOT NULL,
                texto_original TEXT NOT NULL,
                intencion_sugerida TEXT NOT NULL,
                intencion_final TEXT NOT NULL,
                confianza REAL NOT NULL,
                requiere_revision INTEGER NOT NULL,
                prioridad TEXT NOT NULL,
                motivo_prioridad TEXT NOT NULL,
                entidades_json TEXT NOT NULL,
                estado TEXT NOT NULL,
                fecha_programada TEXT,
                personal_asignado_id TEXT,
                personal_asignado_nombre TEXT,
                motivo_cancelacion TEXT,
                es_sintetico INTEGER NOT NULL DEFAULT 1
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS historial_eventos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                folio TEXT NOT NULL,
                fecha_hora TEXT NOT NULL,
                rol_actor TEXT NOT NULL,
                accion TEXT NOT NULL,
                estado_anterior TEXT,
                estado_nuevo TEXT,
                detalle TEXT NOT NULL
            )
            """
        )
        conn.commit()

        cur.execute("SELECT COUNT(*) FROM solicitudes_cuidado")
        if cur.fetchone()[0] == 0:
            ahora = datetime.now()
            ejemplos = [
                {
                    "folio": "EVT_DEMO_2026_001",
                    "usuario_id": "USR_DEMO_01",
                    "usuario_nombre": "Sra. Elena Domínguez (Persona Usuaria Demo)",
                    "zona": "Iztapalapa",
                    "fecha_creacion": (ahora - timedelta(hours=3)).isoformat(timespec="seconds"),
                    "canal": "boton_rapido",
                    "texto_original": "Hoy no vino la persona que me ayuda y necesito apoyo",
                    "intencion_sugerida": "ausencia_cuidador",
                    "intencion_final": "ausencia_cuidador",
                    "confianza": 0.91,
                    "requiere_revision": 0,
                    "prioridad": "ALTA",
                    "motivo_prioridad": "modelo",
                    "entidades_json": json.dumps(
                        {"dias": [], "referencias_tiempo": ["hoy"], "servicios": ["cuidado_domiciliario"], "eventos_reportados": []},
                        ensure_ascii=False,
                    ),
                    "estado": "programada",
                    "fecha_programada": (ahora + timedelta(hours=2)).strftime("%Y-%m-%d 11:00"),
                    "personal_asignado_id": None,
                    "personal_asignado_nombre": None,
                    "motivo_cancelacion": None,
                },
                {
                    "folio": "EVT_DEMO_2026_002",
                    "usuario_id": "USR_DEMO_02",
                    "usuario_nombre": "Sr. Roberto Salinas (Persona Usuaria Demo)",
                    "zona": "Iztapalapa",
                    "fecha_creacion": (ahora - timedelta(minutes=45)).isoformat(timespec="seconds"),
                    "canal": "texto",
                    "texto_original": "Me siento mareado desde esta mañana y necesito ayuda",
                    "intencion_sugerida": "reporte_malestar",
                    "intencion_final": "reporte_malestar",
                    "confianza": 0.62,
                    "requiere_revision": 1,
                    "prioridad": "MEDIA",
                    "motivo_prioridad": "baja_confianza",
                    "entidades_json": json.dumps(
                        {"dias": [], "referencias_tiempo": ["esta mañana"], "servicios": [], "eventos_reportados": ["mareo"]},
                        ensure_ascii=False,
                    ),
                    "estado": "en_revision",
                    "fecha_programada": None,
                    "personal_asignado_id": None,
                    "personal_asignado_nombre": None,
                    "motivo_cancelacion": None,
                },
                {
                    "folio": "EVT_DEMO_2026_003",
                    "usuario_id": "USR_DEMO_01",
                    "usuario_nombre": "Sra. Elena Domínguez (Persona Usuaria Demo)",
                    "zona": "Iztapalapa",
                    "fecha_creacion": (ahora - timedelta(days=1)).isoformat(timespec="seconds"),
                    "canal": "texto",
                    "texto_original": "Quisiera confirmar a qué hora viene la enfermera mañana",
                    "intencion_sugerida": "consulta_servicio",
                    "intencion_final": "consulta_servicio",
                    "confianza": 0.88,
                    "requiere_revision": 0,
                    "prioridad": "BAJA",
                    "motivo_prioridad": "modelo",
                    "entidades_json": json.dumps(
                        {"dias": [], "referencias_tiempo": ["mañana"], "servicios": ["enfermería"], "eventos_reportados": []},
                        ensure_ascii=False,
                    ),
                    "estado": "resuelta",
                    "fecha_programada": (ahora - timedelta(hours=18)).strftime("%Y-%m-%d 09:00"),
                    "personal_asignado_id": "CUI_DEMO_01",
                    "personal_asignado_nombre": "Enf. Laura Méndez (DEMO)",
                    "motivo_cancelacion": None,
                },
            ]
            for e in ejemplos:
                cur.execute(
                    """
                    INSERT INTO solicitudes_cuidado VALUES (
                        :folio, :usuario_id, :usuario_nombre, :zona, :fecha_creacion, :canal,
                        :texto_original, :intencion_sugerida, :intencion_final, :confianza,
                        :requiere_revision, :prioridad, :motivo_prioridad, :entidades_json,
                        :estado, :fecha_programada, :personal_asignado_id, :personal_asignado_nombre,
                        :motivo_cancelacion, 1
                    )
                    """,
                    e,
                )
                cur.execute(
                    """
                    INSERT INTO historial_eventos (folio, fecha_hora, rol_actor, accion, estado_anterior, estado_nuevo, detalle)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        e["folio"],
                        e["fecha_creacion"],
                        "sistema_demo",
                        "CREACION_INICIAL",
                        None,
                        e["estado"],
                        "Registro sintético de demostración cargado al inicializar SQLite operativa.",
                    ),
                )
            conn.commit()


def listar_solicitudes_db(usuario_id: Optional[str] = None) -> List[Dict[str, Any]]:
    query = "SELECT * FROM solicitudes_cuidado"
    params: List[Any] = []
    if usuario_id:
        query += " WHERE usuario_id = ?"
        params.append(usuario_id)
    query += " ORDER BY fecha_creacion DESC"
    with get_db_conn() as conn:
        rows = conn.execute(query, params).fetchall()
        salida = []
        for r in rows:
            d = dict(r)
            d["entidades"] = json.loads(d.pop("entidades_json"))
            d["requiere_revision"] = bool(d["requiere_revision"])
            salida.append(d)
        return salida


def crear_solicitud_db(datos: Dict[str, Any]) -> str:
    folio = f"EVT_DEMO_{datetime.now().strftime('%Y%m%d%H%M%S%f')[:17]}"
    ahora = datetime.now().isoformat(timespec="seconds")
    estado_inicial = "en_revision" if datos["requiere_revision"] else "pendiente"
    with get_db_conn() as conn:
        conn.execute(
            """
            INSERT INTO solicitudes_cuidado VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, 1
            )
            """,
            (
                folio,
                datos["usuario_id"],
                datos["usuario_nombre"],
                datos["zona"],
                ahora,
                datos["canal"],
                datos["texto_original"],
                datos["intencion_sugerida"],
                datos["intencion_sugerida"],
                float(datos["confianza"]),
                1 if datos["requiere_revision"] else 0,
                datos["prioridad"],
                datos["motivo_prioridad"],
                json.dumps(datos["entidades"], ensure_ascii=False),
                estado_inicial,
            ),
        )
        conn.execute(
            """
            INSERT INTO historial_eventos (folio, fecha_hora, rol_actor, accion, estado_anterior, estado_nuevo, detalle)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                folio,
                ahora,
                "persona_usuaria",
                "SOLICITUD_CREADA",
                None,
                estado_inicial,
                f"Solicitud registrada vía {datos['canal']}. Sugerencia: {datos['intencion_sugerida']} ({datos['confianza']:.0%}). Motivo prioridad: {datos['motivo_prioridad']}.",
            ),
        )
        conn.commit()
    return folio


def actualizar_solicitud_db(
    folio: str,
    nuevo_estado: str,
    rol_actor: str,
    intencion_corregida: str,
    prioridad_corregida: str,
    fecha_programada: Optional[str],
    personal_id: Optional[str],
    motivo_cancelacion: Optional[str],
    nota: Optional[str],
) -> Tuple[bool, str]:
    with get_db_conn() as conn:
        row = conn.execute("SELECT * FROM solicitudes_cuidado WHERE folio = ?", (folio,)).fetchone()
        if not row:
            return False, "Folio no encontrado."
        actual = dict(row)
        estado_ant = actual["estado"]

        if nuevo_estado != estado_ant:
            permitidos = TRANSICIONES_PERMITIDAS.get(estado_ant, [])
            if nuevo_estado not in permitidos:
                return False, f"Transición inválida de '{estado_ant}' a '{nuevo_estado}'. Permitidas: {permitidos or 'ninguna (terminal)'}."

        if nuevo_estado == "cancelada" and not (motivo_cancelacion and motivo_cancelacion.strip()):
            return False, "Para cancelar una solicitud es obligatorio documentar el motivo."

        if nuevo_estado == "programada" and not (fecha_programada and fecha_programada.strip()):
            return False, "Para pasar a 'programada' debe indicar fecha y hora de visita."

        personal_nombre = actual["personal_asignado_nombre"]
        personal_final_id = actual["personal_asignado_id"]
        if nuevo_estado == "asignada":
            if not personal_id:
                return False, "Para pasar a 'asignada' debe seleccionar personal cuidador."
            persona = next((p for p in PERSONAL_DEMO if p["personal_id"] == personal_id), None)
            if not persona:
                return False, "Personal cuidador no válido."
            personal_final_id = persona["personal_id"]
            personal_nombre = persona["nombre"]

        req_rev_fin = 0 if nuevo_estado in ("programada", "asignada", "en_atencion", "resuelta", "cancelada") else actual["requiere_revision"]
        ahora = datetime.now().isoformat(timespec="seconds")

        cambios = []
        if nuevo_estado != estado_ant:
            cambios.append(f"Estado: {estado_ant} → {nuevo_estado}")
        if intencion_corregida != actual["intencion_final"]:
            cambios.append(f"Intención validada: {actual['intencion_final']} → {intencion_corregida}")
        if prioridad_corregida != actual["prioridad"]:
            cambios.append(f"Prioridad: {actual['prioridad']} → {prioridad_corregida}")
        if fecha_programada and fecha_programada != actual["fecha_programada"]:
            cambios.append(f"Programación: {fecha_programada}")
        if personal_nombre and personal_final_id != actual["personal_asignado_id"]:
            cambios.append(f"Asignado a: {personal_nombre}")
        if motivo_cancelacion:
            cambios.append(f"Motivo cancelación: {motivo_cancelacion}")
        if nota:
            cambios.append(f"Nota: {nota}")

        conn.execute(
            """
            UPDATE solicitudes_cuidado
            SET estado = ?, intencion_final = ?, prioridad = ?, requiere_revision = ?,
                fecha_programada = ?, personal_asignado_id = ?, personal_asignado_nombre = ?,
                motivo_cancelacion = ?
            WHERE folio = ?
            """,
            (
                nuevo_estado,
                intencion_corregida,
                prioridad_corregida,
                req_rev_fin,
                fecha_programada or actual["fecha_programada"],
                personal_final_id,
                personal_nombre,
                motivo_cancelacion or actual["motivo_cancelacion"],
                folio,
            ),
        )
        conn.execute(
            """
            INSERT INTO historial_eventos (folio, fecha_hora, rol_actor, accion, estado_anterior, estado_nuevo, detalle)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                folio,
                ahora,
                rol_actor,
                "ACTUALIZACION_OPERATIVA",
                estado_ant,
                nuevo_estado,
                " | ".join(cambios) if cambios else "Revisión registrada sin cambios de estado.",
            ),
        )
        conn.commit()
    return True, "Actualización operativa registrada en SQLite."


def obtener_historial_db(folio: str) -> List[Dict[str, Any]]:
    with get_db_conn() as conn:
        rows = conn.execute("SELECT * FROM historial_eventos WHERE folio = ? ORDER BY id ASC", (folio,)).fetchall()
        return [dict(r) for r in rows]


# ==============================================================================
# 3. ADAPTADOR COGNITIVO LOCAL ORACLE-VOZ (BASELINE + RED DE SEGURIDAD RE_URG)
# ==============================================================================
SEED = 42
UMBRAL_CONFIANZA = 0.70

INTENCIONES = [
    "ausencia_cuidador",
    "solicitud_cuidado",
    "reporte_malestar",
    "reprogramacion",
    "consulta_servicio",
    "ayuda_inmediata",
]

PLANTILLAS = {
    "ausencia_cuidador": [
        "mi cuidadora no llegó",
        "hoy no vino la persona que me ayuda",
        "nadie vino a apoyarme hoy",
        "la persona que viene a cuidarme no apareció",
        "mi cuidador faltó",
        "no llegó quien me ayuda en casa",
        "la señora que me apoya no vino",
        "estoy esperando al cuidador y no ha llegado",
    ],
    "solicitud_cuidado": [
        "necesito que venga alguien a ayudarme",
        "necesito apoyo para bañarme",
        "quiero solicitar una visita",
        "necesito ayuda en casa",
        "pueden enviar a una persona cuidadora",
        "quiero pedir apoyo domiciliario",
        "necesito asistencia para mis actividades",
        "requiero apoyo hoy",
    ],
    "reporte_malestar": [
        "me siento mareado",
        "me duele mucho la cabeza",
        "hoy me siento débil",
        "tengo náuseas",
        "me siento mal desde la mañana",
        "tengo dificultad para respirar",
        "me siento muy cansado",
        "tengo dolor y no me siento bien",
    ],
    "reprogramacion": [
        "quiero cambiar mi visita",
        "pueden venir mañana en lugar de hoy",
        "necesito mover la cita",
        "quiero reprogramar el servicio",
        "no puedo recibir la visita hoy",
        "cambien mi cita para el viernes",
        "quiero cancelar la visita",
        "necesito cambiar el horario",
    ],
    "consulta_servicio": [
        "a qué hora viene la enfermera",
        "cuándo llega mi cuidador",
        "quiero saber el horario de mi visita",
        "quién viene a atenderme hoy",
        "a qué hora tengo el servicio",
        "pueden decirme cuándo es mi cita",
        "qué persona viene hoy",
        "quiero consultar mi próxima visita",
    ],
    "ayuda_inmediata": [
        "me caí y no puedo levantarme",
        "necesito ayuda ahora",
        "no puedo respirar bien y estoy solo",
        "me lastimé y no puedo moverme",
        "me siento muy mal y necesito ayuda urgente",
        "me desmayé hace un momento",
        "estoy en el piso y no puedo levantarme",
        "necesito que alguien venga inmediatamente",
    ],
}

PATRONES_URGENCIA = [
    r"(?<!no )(?<!no me )\b(me cai|se cayo|se cayeron|me resbale|se resbalo)\b.*\b(cabeza|golpe|sangr|no (puedo|reacciona|responde))",
    r"no reacciona|no responde|inconsciente|no despierta",
    r"(?<!no )(?<!no me )\bme voy a desmayar|(?<!no )(?<!no me )\bme desmaye|se desmayo",
    r"no puedo (respirar|agarrar aire|levantarme|pararme|moverme|salir)",
    r"\b(dolor de pecho|me duele el pecho|se me cerro el pecho|me aprieta el pecho)\b",
    r"\b(sangrado|sangra|sangre|convulsion|convulsiones)\b",
    r"\b(humo|fuego|incendio|olor a gas|fuga de gas)\b",
    r"\b(entro alguien|entraron a mi casa|me estan robando|tengo miedo)\b",
    r"\b(sobredosis|dos veces (mis|las|el) (pastillas|medicinas|medicamento)|por error)\b.*\b(pastilla|medicina|medicamento)|\b(pastillas|medicinas|medicamento)\b.*\b(dos veces|por error)",
    r"\b(urgente|emergencia|auxilio|ambulancia)\b",
]
RE_URG = [re.compile(p) for p in PATRONES_URGENCIA]


def normalizar_texto(t: str) -> str:
    t = t.replace("¿", " ").replace("¡", " ")
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", t).strip()


def extraer_entidades(texto: str) -> Dict[str, List[str]]:
    t = texto.lower()
    dias = sorted(set([d for d in ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"] if d in t]))
    tiempos = sorted(set([r for r in ["hoy", "mañana", "ahora", "esta mañana", "esta tarde", "esta noche"] if r in t]))
    servicios = [
        k
        for k, pats in {
            "baño": ["bañarme", "baño"],
            "visita": ["visita", "cita"],
            "enfermería": ["enfermera", "enfermero"],
            "cuidado_domiciliario": ["cuidadora", "cuidador", "ayuda en casa"],
        }.items()
        if any(p in t for p in pats)
    ]
    eventos = [
        k
        for k, pats in {
            "caída": ["me caí", "caída", "estoy en el piso"],
            "mareo": ["mareado", "mareada", "mareo"],
            "dolor": ["me duele", "dolor"],
            "dificultad_respiratoria": ["no puedo respirar", "dificultad para respirar"],
            "desmayo": ["me desmayé", "desmayo"],
        }.items()
        if any(p in t for p in pats)
    ]
    return {"dias": dias, "referencias_tiempo": tiempos, "servicios": servicios, "eventos_reportados": eventos}


@st.cache_resource
def cargar_clasificador_oracle():
    rng = random.Random(SEED)
    prefijos = ["", "por favor ", "hola ", "buen día ", "disculpe ", "necesito informar que "]
    sufijos = ["", " hoy", " por favor", " en este momento", " desde esta mañana", " y estoy preocupado"]
    textos, etiquetas = [], []
    for intencion, bases in PLANTILLAS.items():
        generadas = set()
        while len(generadas) < 120:
            frase = f"{rng.choice(prefijos)}{rng.choice(bases)}{rng.choice(sufijos)}"
            generadas.add(re.sub(r"\s+", " ", frase).strip())
        for f in sorted(generadas):
            textos.append(normalizar_texto(f))
            etiquetas.append(intencion)
    vec = TfidfVectorizer(ngram_range=(1, 2))
    X = vec.fit_transform(textos)
    clf = LogisticRegression(max_iter=2000, random_state=SEED).fit(X, etiquetas)
    return vec, clf


def analizar_mensaje_oracle(texto: str) -> Dict[str, Any]:
    vec, clf = cargar_clasificador_oracle()
    limpio = normalizar_texto(texto)
    probs = clf.predict_proba(vec.transform([limpio]))[0]
    idx = int(probs.argmax())
    intencion = str(clf.classes_[idx])
    confianza = float(probs[idx])
    entidades = extraer_entidades(texto)

    eventos = set(entidades["eventos_reportados"])
    if intencion == "ayuda_inmediata" or eventos.intersection({"dificultad_respiratoria", "caída", "desmayo"}):
        prio_base = "ALTA"
    elif intencion in {"solicitud_cuidado", "reporte_malestar"}:
        prio_base = "MEDIA"
    elif intencion in {"consulta_servicio", "reprogramacion"}:
        prio_base = "BAJA"
    else:
        prio_base = "MEDIA"

    hay_urgencia_lexica = any(p.search(limpio) for p in RE_URG)
    if hay_urgencia_lexica:
        prio_final, req_rev, motivo = "ALTA", True, "regla_de_seguridad"
    elif confianza < UMBRAL_CONFIANZA:
        prio_final = "MEDIA" if prio_base == "BAJA" else prio_base
        req_rev, motivo = True, "baja_confianza"
    else:
        prio_final, req_rev, motivo = prio_base, False, "modelo"

    es_emergencia = motivo == "regla_de_seguridad" or intencion == "ayuda_inmediata"
    return {
        "intencion_sugerida": intencion,
        "confianza": round(confianza, 4),
        "requiere_revision": req_rev,
        "prioridad": prio_final,
        "motivo_prioridad": motivo,
        "es_emergencia": es_emergencia,
        "entidades": entidades,
    }


# ==============================================================================
# 4. MOTOR ANALÍTICO (LECTURA DE CSV CONSOLIDADOS Y REGLAS METODOLÓGICAS)
# ==============================================================================
@st.cache_data
def cargar_csv_analitico(nombre_archivo: str, dtype: Optional[Dict[str, Any]] = None) -> Optional[pd.DataFrame]:
    ruta = DATA_DIR / nombre_archivo
    if not ruta.exists():
        return None
    return pd.read_csv(ruta, encoding="utf-8-sig", dtype=dtype)


def render_pie_metodologico(fuente: str, periodo: str, universo: str, naturaleza: str, limitaciones: str) -> None:
    st.markdown(
        f"""
        <div class="sipc-meta-footer">
            <strong>Fuente:</strong> {fuente} &nbsp;|&nbsp;
            <strong>Periodo:</strong> {periodo} &nbsp;|&nbsp;
            <strong>Universo:</strong> {universo} &nbsp;|&nbsp;
            <strong>Naturaleza:</strong> {naturaleza}
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Ver restricciones metodológicas y alcance de este indicador"):
        st.caption(limitaciones)


# ==============================================================================
# 5. INICIALIZACIÓN Y NAVEGACIÓN POR ROL
# ==============================================================================
init_operativa_db()

ROLES = {
    "persona_usuaria": "Persona Usuaria (Portal Móvil)",
    "coordinacion": "Coordinación Operativa",
    "cuidador": "Personal Cuidador",
    "planeacion": "Planeación Territorial (Analítica)",
}

with st.sidebar:
    st.markdown("### UNRC · Ciencia de Datos")
    st.markdown("## SIPC-AM v1.0")
    st.caption("Sistema Institucional de Planeación y Coordinación de Cuidados")
    st.divider()

    rol_activo = st.selectbox(
        "Rol activo (Selector Demo):",
        options=list(ROLES.keys()),
        format_func=lambda k: ROLES[k],
        index=1,
    )

    if rol_activo == "persona_usuaria":
        entornos_disponibles = ["Portal de Atención"]
    elif rol_activo == "cuidador":
        entornos_disponibles = ["Centro de Coordinación"]
    elif rol_activo == "planeacion":
        entornos_disponibles = ["Sala de Planeación"]
    else:
        entornos_disponibles = ["Portal de Atención", "Centro de Coordinación", "Sala de Planeación"]

    entorno_seleccionado = st.radio("Entorno de trabajo:", entornos_disponibles)

    st.divider()
    st.warning(
        "**Entorno de Demostración:** Los registros operativos son sintéticos. "
        "Los datos analíticos provienen de CP08 consolidado (solo lectura)."
    )

# ==============================================================================
# ENTORNO 1: PORTAL DE ATENCIÓN DOMICILIARIA (MÓVIL PRIMERO)
# ==============================================================================
if entorno_seleccionado == "Portal de Atención":
    USUARIO_DEMO = {
        "id": "USR_DEMO_01",
        "nombre": "Sra. Elena Domínguez (Persona Usuaria Demo)",
        "zona": "Iztapalapa",
    }

    st.markdown("## Portal de Atención Domiciliaria")
    st.markdown(
        """
        <div class="sipc-emergency">
            <strong>¿Tiene una emergencia médica o caída grave?</strong><br/>
            Llame de inmediato al <strong>911</strong> en México. Este portal coordina visitas programadas y no sustituye servicios de urgencia ni emite diagnóstico clínico.
        </div>
        """,
        unsafe_allow_html=True,
    )

    mis_solicitudes = listar_solicitudes_db(usuario_id=USUARIO_DEMO["id"])
    proxima = next(
        (s for s in mis_solicitudes if s["fecha_programada"] and s["estado"] not in ("resuelta", "cancelada")),
        None,
    )

    st.markdown("### Próxima Atención Programada")
    if proxima:
        st.markdown(
            f"""
            <div class="sipc-card-highlight">
                <strong>Fecha y hora:</strong> {proxima['fecha_programada']}<br/>
                <strong>Folio:</strong> {proxima['folio']} &nbsp;|&nbsp; <strong>Estado:</strong> {proxima['estado'].upper()}<br/>
                <strong>Personal asignado:</strong> {proxima['personal_asignado_nombre'] or 'Pendiente de asignación'}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("No tiene visitas pendientes programadas en este momento.")

    st.markdown("### Solicitar Apoyo")
    st.caption("Seleccione una opción rápida o describa lo que necesita. Podrá revisar su mensaje antes de enviarlo.")

    col_b1, col_b2 = st.columns(2)
    if "portal_texto" not in st.session_state:
        st.session_state.portal_texto = ""
        st.session_state.portal_canal = "texto"

    with col_b1:
        if st.button("Tengo malestar físico", use_container_width=True):
            st.session_state.portal_texto = "Me siento mareado desde esta mañana y necesito valoración"
            st.session_state.portal_canal = "boton_rapido"
        if st.button("Consultar horario de visita", use_container_width=True):
            st.session_state.portal_texto = "Quisiera saber a qué hora viene mi enfermera hoy"
            st.session_state.portal_canal = "boton_rapido"

    with col_b2:
        if st.button("Mi cuidador no llegó", use_container_width=True):
            st.session_state.portal_texto = "Hoy no vino la persona que me ayuda y sigo esperando"
            st.session_state.portal_canal = "boton_rapido"
        if st.button("Cambiar fecha de cita", use_container_width=True):
            st.session_state.portal_texto = "Necesito cambiar mi visita para mañana por favor"
            st.session_state.portal_canal = "boton_rapido"

    texto_usuario = st.text_area(
        "Mensaje o detalle de su solicitud:",
        value=st.session_state.portal_texto,
        height=100,
        placeholder="Ejemplo: Hoy no vino mi cuidadora y necesito apoyo para bañarme...",
    )
    if texto_usuario != st.session_state.portal_texto:
        st.session_state.portal_texto = texto_usuario
        st.session_state.portal_canal = "texto"

    col_act1, col_act2 = st.columns([2, 1])
    with col_act1:
        revisar_btn = st.button("Revisar mensaje antes de enviar", type="primary", use_container_width=True)
    with col_act2:
        voz_btn = st.button("Dictar por voz (Pendiente)", use_container_width=True)

    if voz_btn:
        st.warning(
            "Adaptador de voz (Whisper local) explícitamente pendiente de validación WER con audio real. "
            "No se simulan transcripciones exitosas; utilice texto o botones rápidos."
        )

    if revisar_btn and texto_usuario.strip():
        st.session_state.previsualizacion_oracle = analizar_mensaje_oracle(texto_usuario.strip())

    if "previsualizacion_oracle" in st.session_state and st.session_state.previsualizacion_oracle and texto_usuario.strip():
        prev = st.session_state.previsualizacion_oracle
        st.markdown("#### Confirme su solicitud antes de registrarla")
        st.write(f"**Texto a enviar:** “{texto_usuario.strip()}”")
        st.write(
            f"**Categoría sugerida:** `{prev['intencion_sugerida']}` "
            f"(Confianza: {prev['confianza']*100:.0f}%) | **Prioridad operativa:** `{prev['prioridad']}`"
        )
        if prev["es_emergencia"]:
            st.error(
                "ALERTA DE SEGURIDAD: Se detectaron palabras de posible urgencia. "
                "Si está en peligro o requiere atención médica inmediata, llame al 911."
            )
        if st.button("Confirmar y enviar solicitud", type="primary"):
            folio_nuevo = crear_solicitud_db(
                {
                    "usuario_id": USUARIO_DEMO["id"],
                    "usuario_nombre": USUARIO_DEMO["nombre"],
                    "zona": USUARIO_DEMO["zona"],
                    "canal": st.session_state.portal_canal,
                    "texto_original": texto_usuario.strip(),
                    **prev,
                }
            )
            st.session_state.previsualizacion_oracle = None
            st.session_state.portal_texto = ""
            st.success(f"Solicitud registrada con folio **{folio_nuevo}**. Un coordinador revisará su caso.")
            st.rerun()

    st.divider()
    st.markdown("### Historial de Mis Solicitudes (Datos Sintéticos Demo)")
    for s in mis_solicitudes:
        with st.container(border=True):
            st.markdown(f"**{s['folio']}** — Estado: `{s['estado'].upper()}` | Prioridad: `{s['prioridad']}`")
            st.write(s["texto_original"])
            st.caption(f"Registrado: {s['fecha_creacion']} | Categoría validada: {s['intencion_final']}")

# ==============================================================================
# ENTORNO 2: CENTRO DE COORDINACIÓN OPERATIVA
# ==============================================================================
elif entorno_seleccionado == "Centro de Coordinación":
    st.markdown("## Centro de Coordinación Operativa")
    st.caption("Tablero derivado en tiempo real de SQLite operativa (Registros sintéticos de demostración).")

    todas = listar_solicitudes_db()
    df_sol = pd.DataFrame(todas)

    # KPIs derivados reales
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="sipc-card"><div class="sipc-kpi-label">Total Solicitudes Demo</div>'
            f'<div class="sipc-kpi-value">{len(todas)}</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        pend_rev = sum(1 for x in todas if x["requiere_revision"])
        st.markdown(
            f'<div class="sipc-card"><div class="sipc-kpi-label">Pendientes Revisión Humana</div>'
            f'<div class="sipc-kpi-value" style="color:#D97706;">{pend_rev}</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        alta = sum(1 for x in todas if x["prioridad"] == "ALTA")
        st.markdown(
            f'<div class="sipc-card"><div class="sipc-kpi-label">Prioridad ALTA</div>'
            f'<div class="sipc-kpi-value" style="color:#B54747;">{alta}</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        prog_asig = sum(1 for x in todas if x["estado"] in ("programada", "asignada", "en_atencion"))
        st.markdown(
            f'<div class="sipc-card"><div class="sipc-kpi-label">Activas en Ruta/Agenda</div>'
            f'<div class="sipc-kpi-value" style="color:#38866B;">{prog_asig}</div></div>',
            unsafe_allow_html=True,
        )

    # Filtros y exportación
    f1, f2, f3, f4 = st.columns([2, 2, 2, 2])
    with f1:
        f_estado = st.selectbox("Filtrar por estado:", ["Todos"] + ESTADOS_VALIDOS)
    with f2:
        f_prio = st.selectbox("Filtrar por prioridad:", ["Todas", "ALTA", "MEDIA", "BAJA"])
    with f3:
        f_rev = st.checkbox("Solo revisión humana pendiente")
    with f4:
        if not df_sol.empty:
            csv_export = df_sol.drop(columns=["entidades"], errors="ignore").to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Exportar bandeja CSV",
                data=csv_export,
                file_name="sipc_am_bandeja_demo.csv",
                mime="text/csv",
                use_container_width=True,
            )

    filtradas = todas
    if f_estado != "Todos":
        filtradas = [x for x in filtradas if x["estado"] == f_estado]
    if f_prio != "Todas":
        filtradas = [x for x in filtradas if x["prioridad"] == f_prio]
    if f_rev:
        filtradas = [x for x in filtradas if x["requiere_revision"]]

    col_tabla, col_detalle = st.columns([1.35, 1])

    with col_tabla:
        st.markdown("### Bandeja de Solicitudes")
        if filtradas:
            df_vista = pd.DataFrame(filtradas)[
                ["folio", "fecha_creacion", "usuario_nombre", "intencion_final", "prioridad", "estado", "requiere_revision"]
            ]
            st.dataframe(df_vista, use_container_width=True, hide_index=True)
        else:
            st.info("No hay solicitudes que coincidan con los filtros.")

    with col_detalle:
        st.markdown("### Inspección y Gestión de Caso")
        if filtradas:
            folios = [x["folio"] for x in filtradas]
            folio_sel = st.selectbox("Seleccione folio a gestionar:", folios)
            caso = next(x for x in filtradas if x["folio"] == folio_sel)

            with st.container(border=True):
                st.markdown(f"**{caso['folio']}** — {caso['usuario_nombre']} ({caso['zona']})")
                st.write(f"**Texto original:** “{caso['texto_original']}”")
                st.caption(
                    f"Sugerencia modelo: `{caso['intencion_sugerida']}` ({caso['confianza']*100:.0f}%) | "
                    f"Motivo prioridad: `{caso['motivo_prioridad']}` | Entidades: {caso['entidades']}"
                )

                permitidos = [caso["estado"]] + TRANSICIONES_PERMITIDAS.get(caso["estado"], [])
                with st.form(key=f"form_{caso['folio']}"):
                    c_int = st.selectbox(
                        "Intención validada por humano:",
                        INTENCIONES,
                        index=INTENCIONES.index(caso["intencion_final"]) if caso["intencion_final"] in INTENCIONES else 0,
                    )
                    c_prio = st.selectbox(
                        "Prioridad operativa:",
                        ["ALTA", "MEDIA", "BAJA"],
                        index=["ALTA", "MEDIA", "BAJA"].index(caso["prioridad"]),
                    )
                    c_est = st.selectbox("Siguiente estado permitido:", permitidos)
                    c_fecha = st.text_input(
                        "Fecha y hora programada (obligatorio para 'programada'):",
                        value=caso["fecha_programada"] or datetime.now().strftime("%Y-%m-%d 12:00"),
                    )
                    opciones_personal = [""] + [p["personal_id"] for p in PERSONAL_DEMO]
                    idx_p = opciones_personal.index(caso["personal_asignado_id"]) if caso["personal_asignado_id"] in opciones_personal else 0
                    c_pers = st.selectbox(
                        "Personal cuidador asignado (obligatorio para 'asignada'):",
                        opciones_personal,
                        index=idx_p,
                        format_func=lambda pid: next((p["nombre"] for p in PERSONAL_DEMO if p["personal_id"] == pid), "Sin asignar"),
                    )
                    c_canc = st.text_input("Motivo de cancelación (obligatorio si estado = 'cancelada'):")
                    c_nota = st.text_input("Nota de auditoría:")

                    guardar = st.form_submit_button("Aplicar transición y guardar en bitácora", type="primary")
                    if guardar:
                        ok, msg = actualizar_solicitud_db(
                            folio=caso["folio"],
                            nuevo_estado=c_est,
                            rol_actor=rol_activo,
                            intencion_corregida=c_int,
                            prioridad_corregida=c_prio,
                            fecha_programada=c_fecha,
                            personal_id=c_pers or None,
                            motivo_cancelacion=c_canc or None,
                            nota=c_nota or None,
                        )
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)

            st.markdown("#### Bitácora de Auditoría del Folio")
            for h in obtener_historial_db(caso["folio"]):
                st.caption(f"**{h['fecha_hora']}** [{h['rol_actor']}]: {h['detalle']}")

# ==============================================================================
# ENTORNO 3: SALA DE PLANEACIÓN TERRITORIAL Y PROSPECTIVA
# ==============================================================================
elif entorno_seleccionado == "Sala de Planeación":
    st.markdown("## Sala de Planeación Territorial y Prospectiva")
    st.caption("Consulta agregada de solo lectura sobre los resultados científicos consolidados (CP08).")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Panorama-AM (Demografía y A14)",
            "2. Priorización Territorial (IPDA 2040)",
            "3. Simulador SIRAG-D (A17)",
            "4. Encuestas y Modelo Financiero",
        ]
    )

    # -------------------- TAB 1: PANORAMA-AM --------------------
    with tab1:
        df_grupos = cargar_csv_analitico("DimGrupoEtario.csv")
        df_sexos = cargar_csv_analitico("DimSexo.csv")
        df_ent = cargar_csv_analitico("DimEntidad.csv", dtype={"EntidadID": str})
        df_prior = cargar_csv_analitico("FactPrioridadTerritorial.csv", dtype={"MunicipioID": str, "EntidadID": str})

        if df_grupos is None or df_ent is None:
            st.error(
                "No se encontraron los archivos CSV en la carpeta `datos/`. "
                "Extraiga los CSV de `Panorama_AM_Modelo_Consolidado.zip` dentro de `datos/`."
            )
        else:
            col_f1, col_f2, col_f3, col_f4 = st.columns(4)
            with col_f1:
                ambito = st.selectbox("Ámbito territorial:", ["Nacional", "Estatal", "Municipal"])
            with col_f2:
                if ambito == "Estatal":
                    ent_sel = st.selectbox(
                        "Entidad Federativa:",
                        df_ent["EntidadID"].tolist(),
                        format_func=lambda x: f"{x} - {df_ent[df_ent['EntidadID']==x]['Entidad'].iloc[0]}",
                    )
                elif ambito == "Municipal" and df_prior is not None:
                    mun_list = df_prior.sort_values("Poblacion60Mas2040", ascending=False)["MunicipioID"].tolist()
                    idx_izt = mun_list.index("09007") if "09007" in mun_list else 0
                    mun_sel = st.selectbox(
                        "Municipio / Alcaldía:",
                        mun_list,
                        index=idx_izt,
                        format_func=lambda x: f"{x} - {df_prior[df_prior['MunicipioID']==x]['Municipio'].iloc[0]}",
                    )
                else:
                    st.text_input("Territorio:", value="Estados Unidos Mexicanos", disabled=True)

            with col_f3:
                anio_sel = st.selectbox("Año de referencia:", [2026, 2040, 2050, 2070] if ambito != "Municipal" else [2026, 2040])
            with col_f4:
                esc_sel = st.selectbox(
                    "Escenario A14:",
                    [1, 2, 3],
                    index=1,
                    format_func=lambda x: {1: "1 - Reducción relativa (0.8x)", 2: "2 - Referencia (1.0x)", 3: "3 - Incremento relativo (1.2x)"}[x],
                )

            if ambito == "Municipal" and df_prior is not None:
                fila_m = df_prior[df_prior["MunicipioID"] == mun_sel].iloc[0]
                mult = {1: 0.8, 2: 1.0, 3: 1.2}[esc_sel]
                pob60 = fila_m["Poblacion_2026"] if anio_sel == 2026 else fila_m["Poblacion_2040"]
                nec_base = fila_m["NecesidadAdicionalEstimada_2026"] if anio_sel == 2026 else fila_m["NecesidadAdicionalEstimada_2040"]
                nec_esc = nec_base * mult
                prev = (nec_esc / pob60) * 100 if pob60 > 0 else 0

                m1, m2, m3 = st.columns(3)
                m1.metric(f"Población 60+ ({anio_sel})", f"{pob60:,.0f}")
                m2.metric(f"Necesidad Adicional Estimada ({anio_sel})", f"{nec_esc:,.3f}")
                m3.metric("Prevalencia Implícita", f"{prev:.2f}%")

                render_pie_metodologico(
                    fuente="CONAPO Municipal + Modelo A14 (ENASIC 2022)",
                    periodo=f"Año {anio_sel} (Horizonte municipal 1990–2040)",
                    universo=f"{fila_m['Municipio']}, {fila_m['Entidad']} ({mun_sel})",
                    naturaleza="Proyección demográfica condicionada (NO clínica)",
                    limitaciones="Población 85+ municipal reconstruida proporcionalmente. Los escenarios ±20% son sensibilidad, no intervalos de confianza.",
                )
            else:
                df_demo = (
                    cargar_csv_analitico("FactDemografiaNacional.csv")
                    if ambito == "Nacional"
                    else cargar_csv_analitico("FactDemografiaEstatal.csv", dtype={"EntidadID": str})
                )
                df_proy = (
                    cargar_csv_analitico("FactProyeccionCuidadosNacional.csv")
                    if ambito == "Nacional"
                    else cargar_csv_analitico("FactProyeccionCuidadosEstatal.csv", dtype={"EntidadID": str})
                )
                df_seg = cargar_csv_analitico("DimSegmentoMayor.csv")

                if df_demo is not None and df_proy is not None:
                    if ambito == "Estatal":
                        df_demo = df_demo[df_demo["EntidadID"] == ent_sel]
                        df_proy = df_proy[df_proy["EntidadID"] == ent_sel]

                    d_anio = df_demo[df_demo["Anio"] == anio_sel].merge(df_grupos, on="GrupoEtarioID")
                    pob_tot = d_anio["Poblacion"].sum()
                    pob_60 = d_anio[d_anio["PoblacionMayor60"] == 1]["Poblacion"].sum()
                    pob_80 = d_anio[d_anio["PoblacionMayor80"] == 1]["Poblacion"].sum()

                    p_anio = df_proy[(df_proy["Anio"] == anio_sel) & (df_proy["EscenarioID"] == esc_sel)]
                    nec_tot = p_anio["NecesidadAdicionalEstimada"].sum()
                    prev_imp = (nec_tot / pob_60) * 100 if pob_60 > 0 else 0

                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric(f"Población 60+ ({anio_sel})", f"{pob_60:,.0f}")
                    k2.metric(f"% sobre Población Total", f"{(pob_60/pob_tot)*100:.2f}%")
                    k3.metric(f"Población 80+ ({anio_sel})", f"{pob_80:,.0f}")
                    k4.metric(f"Necesidad Estimada A14 ({anio_sel})", f"{nec_tot:,.3f}", f"Prev. implícita: {prev_imp:.2f}%")

                    g1, g2 = st.columns(2)
                    with g1:
                        serie = (
                            df_demo.merge(df_grupos[["GrupoEtarioID", "PoblacionMayor60"]], on="GrupoEtarioID")
                            .query("PoblacionMayor60 == 1")
                            .groupby("Anio", as_index=False)["Poblacion"]
                            .sum()
                        )
                        fig_line = px.line(
                            serie,
                            x="Anio",
                            y="Poblacion",
                            title="Trayectoria Demográfica Población 60+ (CONAPO)",
                            color_discrete_sequence=["#153F32"],
                        )
                        fig_line.update_layout(plot_bgcolor="white", paper_bgcolor="white", margin=dict(t=40, b=20))
                        st.plotly_chart(fig_line, use_container_width=True)

                    with g2:
                        if df_seg is not None and df_sexos is not None:
                            seg_df = (
                                p_anio.merge(df_seg, on="SegmentoMayorID")
                                .merge(df_sexos, on="SexoID")
                                .groupby(["SegmentoMayor", "Sexo"], as_index=False)["NecesidadAdicionalEstimada"]
                                .sum()
                            )
                            fig_bar = px.bar(
                                seg_df,
                                x="SegmentoMayor",
                                y="NecesidadAdicionalEstimada",
                                color="Sexo",
                                barmode="group",
                                title=f"Necesidad Adicional Estimada por Segmento y Sexo ({anio_sel})",
                                color_discrete_sequence=["#38866B", "#70AD98"],
                            )
                            fig_bar.update_layout(plot_bgcolor="white", paper_bgcolor="white", margin=dict(t=40, b=20))
                            st.plotly_chart(fig_bar, use_container_width=True)

                    render_pie_metodologico(
                        fuente="CONAPO + Modelo A14 (ENASIC 2022)",
                        periodo=f"Año {anio_sel} (Serie 1950–2070)",
                        universo=ambito,
                        naturaleza="Observado / Proyectado condicionado",
                        limitaciones="No acumular población entre años. No sumar escenarios. DimSegmentoMayor es distinta de DimGrupoEtario.",
                    )

    # -------------------- TAB 2: IPDA 2040 --------------------
    with tab2:
        df_prior = cargar_csv_analitico("FactPrioridadTerritorial.csv", dtype={"MunicipioID": str, "EntidadID": str})
        if df_prior is not None:
            st.markdown("### Priorización Territorial Municipal — Horizonte 2040 (IPDA)")
            ent_filtro = st.selectbox(
                "Filtrar entidad:",
                ["Todas (Top 30 Nacional)"] + sorted(df_prior["Entidad"].unique().tolist()),
            )
            sub_ipda = df_prior if ent_filtro.startswith("Todas") else df_prior[df_prior["Entidad"] == ent_filtro]
            sub_ipda = sub_ipda.sort_values("IPDA", ascending=False).head(30)

            cols_ipda = [
                "RankingNacional",
                "MunicipioID",
                "Municipio",
                "Entidad",
                "IPDA",
                "RankingMinimo",
                "RankingMaximo",
                "NecesidadAdicionalEstimada_2040",
                "RankingMagnitud2040",
                "TipologiaTerritorial",
            ]
            st.dataframe(sub_ipda[cols_ipda], use_container_width=True, hide_index=True)

            render_pie_metodologico(
                fuente="Modelo A15 — Índice de Priorización Demográfica y Asistencial (IPDA)",
                periodo="Horizonte fijo 2040",
                universo="2,475 municipios evaluados",
                naturaleza="Índice normativo compuesto (NO déficit asistencial)",
                limitaciones="495 municipios concentran 80.17% de la necesidad estimada 2040. Dimensiones presentan correlación alta (rho .968/.974). No usar ranking como decisión automática.",
            )

    # -------------------- TAB 3: SIMULADOR SIRAG-D (A17) --------------------
    with tab3:
        df_sim = cargar_csv_analitico("FactSimulacionOperativa.csv", dtype={"MunicipioID": str})
        if df_sim is not None:
            st.markdown("### Comparador de Capacidad Operativa — SIRAG-D (Iztapalapa)")
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                sim_anio = st.selectbox("Año escenario:", [2026, 2040], key="sim_anio")
            with s2:
                sim_cap = st.selectbox("Captación de demanda:", [0.01, 0.03, 0.05], format_func=lambda x: f"{x*100:.0f} % ({x})")
            with s3:
                sim_frec = st.selectbox("Frecuencia anual (visitas):", [6, 12, 24], index=1)
            with s4:
                sim_pers = st.selectbox("Personal cuidador evaluado:", [2, 4, 6, 8, 10, 15], index=1)

            fila_sim = df_sim[
                (df_sim["Anio"] == sim_anio)
                & (df_sim["Captacion"].round(4) == round(sim_cap, 4))
                & (df_sim["FrecuenciaAnual"] == sim_frec)
                & (df_sim["Personal"] == sim_pers)
            ]

            if fila_sim.empty:
                st.warning("Configuración fuera de la cuadrícula evaluada en A17. No se interpolan resultados.")
            else:
                r = fila_sim.iloc[0]
                factible = bool(r["ConfiguracionFactible"])
                if factible:
                    st.success("CONFIGURACIÓN FACTIBLE: Cumple simultáneamente ≥95% atendidas, ≤85% utilización y ≥90% inicios en 1 jornada en ≥90% de las réplicas.")
                else:
                    st.error("CONFIGURACIÓN NO FACTIBLE bajo los umbrales operativos definidos en A17.")

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Porcentaje Atendido", f"{r['PorcentajeAtendido_mean']:.3f}%", "Meta: ≥ 95.0%")
                c2.metric("Utilización de Personal", f"{r['UtilizacionPersonal_mean']:.3f}%", "Meta: ≤ 85.0%")
                c3.metric("Espera Media (Horas Lab.)", f"{r['EsperaMediaHorasLaborales_mean']:.3f} h", f"Usuarios esp.: {r['UsuariosEsperados']:.1f}")
                c4.metric("Réplicas en Cumplimiento", f"{r['PorcentajeReplicasCumplimiento']:.1f}%", "Meta: ≥ 90.0% (30 réplicas)")

                curva = df_sim[
                    (df_sim["Anio"] == sim_anio)
                    & (df_sim["Captacion"].round(4) == round(sim_cap, 4))
                    & (df_sim["FrecuenciaAnual"] == sim_frec)
                ].sort_values("Personal")

                fig_sim = go.Figure()
                fig_sim.add_trace(
                    go.Bar(
                        x=curva["Personal"].astype(str) + " cuid.",
                        y=curva["PorcentajeAtendido_mean"],
                        name="% Solicitudes Atendidas",
                        marker_color="#38866B",
                    )
                )
                fig_sim.add_trace(
                    go.Bar(
                        x=curva["Personal"].astype(str) + " cuid.",
                        y=curva["UtilizacionPersonal_mean"],
                        name="% Utilización Personal",
                        marker_color="#70AD98",
                    )
                )
                fig_sim.update_layout(
                    barmode="group",
                    title=f"Sensibilidad por Dotación de Personal — Iztapalapa {sim_anio} (Captación {sim_cap*100:.0f}%, Frec. {sim_frec})",
                    yaxis_range=[0, 105],
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                )
                st.plotly_chart(fig_sim, use_container_width=True)

            render_pie_metodologico(
                fuente="Modelo A17 (SIRAG-D) — Simulación de Eventos Discretos (30 réplicas, semilla 42)",
                periodo=f"Horizonte 250 jornadas de 8h — Año {sim_anio}",
                universo="Alcaldía Iztapalapa (09007) — Demanda condicionada A14",
                naturaleza="Simulación DES hipotética (NO operación observada ni rutas reales)",
                limitaciones="No evalúa personal intermedio no listado (ej. 3 cuidadores). No incorpora rutas geográficas reales ni prioridades clínicas.",
            )

    # -------------------- TAB 4: ENCUESTAS Y MODELO FINANCIERO --------------------
    with tab4:
        st.markdown("### Indicadores de Cuidados y Salud (ENASIC 2022 / ENADID 2023 / ENSANUT 2023)")
        df_cuid = cargar_csv_analitico("FactCuidados.csv")
        if df_cuid is not None:
            res_c = (
                df_cuid.groupby(["Indicador", "Fuente", "Universo"], as_index=False)[
                    ["MuestraValida", "NumeradorPonderado", "DenominadorPonderado"]
                ]
                .sum()
            )
            res_c["Prevalencia (%)"] = ((res_c["NumeradorPonderado"] / res_c["DenominadorPonderado"]) * 100).round(3)
            st.dataframe(res_c[["Indicador", "Fuente", "Universo", "MuestraValida", "Prevalencia (%)"]], use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("### Supuestos Financieros de Planeación (`6.1 modelo_financiero.py`)")
        st.info("Cifras de planeación financiera (MXN). No representan cotizaciones comerciales ni deben mezclarse automáticamente con A17.")

        f_col1, f_col2, f_col3 = st.columns(3)
        f_col1.metric("VPN Base Sin Valor Terminal", "-$5.25 M MXN", "TIR: -13%")
        f_col2.metric("VPN Base Con Valor Terminal", "+$0.70 M MXN", "Tasa descuento: 15%")
        f_col3.metric("EBITDA Proyectado Año 5", "$4.27 M MXN", "Horizonte: Año 0 + 5 años")

        df_lineas = pd.DataFrame(
            [
                {"Línea de Negocio": "Licencia dashboard analítico territorial (entidades)", "Precio Base (MXN)": "$600,000 / año"},
                {"Línea de Negocio": "Módulo ORACLE-Voz institucional (complemento 50%)", "Precio Base (MXN)": "$350,000 / año"},
                {"Línea de Negocio": "Diagnósticos estatales / consultoría", "Precio Base (MXN)": "$450,000 / proyecto"},
                {"Línea de Negocio": "ORACLE-Voz proveedores de cuidado (SaaS)", "Precio Base (MXN)": "$6,500 / mes"},
                {"Línea de Negocio": "Reportes de inteligencia de mercado", "Precio Base (MXN)": "$35,000 / reporte"},
            ]
        )
        st.table(df_lineas)
