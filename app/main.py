"""AttritionIQ API. Run: uvicorn app.main:app"""
import io, os, secrets
from contextlib import asynccontextmanager
import pandas as pd
from fastapi import FastAPI, Depends, HTTPException, Header, UploadFile, File, Query
from pydantic import ValidationError
from sqlalchemy import select, func
from sqlalchemy.orm import Session
from app import core
from app.db import Base, engine, get_db
from app.models import Employee, Prediction, Intervention, AuditLog
from app.schemas import (EmployeeIn, EmployeeOut, PredictionOut, InterventionIn, InterventionPatch, InterventionOut)

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")
SURVIVAL_PATH = os.getenv("SURVIVAL_PATH", "models/survival.joblib")

@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)  # use Alembic migrations for production schema changes
    app.state.bundle = core.load_bundle(MODEL_PATH)
    app.state.survival = core.load_bundle(SURVIVAL_PATH) if os.path.exists(SURVIVAL_PATH) else None
    yield

app = FastAPI(title="AttritionIQ", version="1.0.0", lifespan=lifespan)

def require_key(x_api_key: str | None = Header(default=None)):
    expected = os.getenv("API_KEY")
    if expected and not secrets.compare_digest(x_api_key or "", expected):
        raise HTTPException(401, "Invalid or missing X-API-Key")

def actor(x_actor: str | None = Header(default=None)): return x_actor or "api"
auth = [Depends(require_key)]

def audit(db, who, action, detail): db.add(AuditLog(actor=who, action=action, detail=detail))

def to_df(rows): return pd.DataFrame([{**{c: getattr(r, c) for c in ["gender", *core.FEATURES]}} for r in rows])

def get_emp(db, emp_id):
    e = db.get(Employee, emp_id)
    if not e: raise HTTPException(404, "Employee not found")
    return e

def score_and_store(db, emp, explainer="occlusion"):
    res = core.predict_frame(app.state.bundle, to_df([emp]), method=explainer)[0]
    db.add(Prediction(employee_id=emp.id, risk=res["risk"], band=res["band"], flagged=res["flagged"],
                      model_version=res["model_version"], drivers=res["drivers"], recommendations=res["recommendations"]))
    return res

def upsert(db, data: EmployeeIn):
    e = db.scalar(select(Employee).where(Employee.external_id == data.external_id))
    if e is None: e = Employee(**data.model_dump()); db.add(e)
    else:
        for k, v in data.model_dump().items(): setattr(e, k, v)
    db.flush(); return e

def latest_rows(db):
    latest = select(func.max(Prediction.id)).group_by(Prediction.employee_id)
    return db.execute(select(Prediction, Employee).join(Employee, Prediction.employee_id == Employee.id)
                      .where(Prediction.id.in_(latest))).all()

@app.get("/health")
def health():
    return {"status": "ok", "model_version": app.state.bundle["version"]}

@app.get("/model", dependencies=auth)
def model_card():
    b = app.state.bundle
    return {"version": b["version"], "threshold": b["threshold"], "band_cuts": b["band_cuts"], "metrics": b["metrics"],
            "features": core.FEATURES, "note": "gender excluded from model; used for fairness audit only"}

@app.post("/predict", response_model=PredictionOut, dependencies=auth)
def predict_stateless(emp: EmployeeIn, explainer: str = Query("occlusion", pattern="^(occlusion|shapley)$")):
    return core.predict_frame(app.state.bundle, pd.DataFrame([emp.model_dump()]), method=explainer)[0]

@app.post("/employees", response_model=EmployeeOut, status_code=201, dependencies=auth)
def create_employee(data: EmployeeIn, db: Session = Depends(get_db), who: str = Depends(actor)):
    e = upsert(db, data); audit(db, who, "employee.upsert", {"external_id": data.external_id}); db.commit(); return e

@app.post("/employees/bulk", dependencies=auth)
async def bulk(file: UploadFile = File(...), score: bool = True, db: Session = Depends(get_db), who: str = Depends(actor)):
    df = pd.read_csv(io.BytesIO(await file.read())); ok, errors = 0, []
    df.columns = df.columns.str.strip()

# Support IBM Kaggle dataset employee ID
if "external_id" not in df.columns:
    if "EmployeeNumber" in df.columns:
        df = df.rename(
            columns={"EmployeeNumber": "external_id"}
        )
    elif "employee_number" in df.columns:
        df = df.rename(
            columns={"employee_number": "external_id"}
        )

if "external_id" in df.columns:
    df["external_id"] = df["external_id"].astype(str)
    for i, rec in enumerate(df.to_dict("records")):
        try: e = upsert(db, EmployeeIn(**rec))
        except ValidationError as ex: errors.append({"row": i + 2, "error": ex.errors()[0]["msg"], "field": str(ex.errors()[0]["loc"])}); continue
        if score: score_and_store(db, e)
        ok += 1
    audit(db, who, "employee.bulk", {"ok": ok, "errors": len(errors)}); db.commit()
    return {"imported": ok, "errors": errors[:50], "error_count": len(errors)}

@app.get("/employees", response_model=list[EmployeeOut], dependencies=auth)
def list_employees(department: str | None = None, limit: int = Query(50, le=500), offset: int = 0, db: Session = Depends(get_db)):
    q = select(Employee).order_by(Employee.id).limit(limit).offset(offset)
    if department: q = q.where(Employee.department == department)
    return db.scalars(q).all()

@app.get("/employees/{emp_id}", response_model=EmployeeOut, dependencies=auth)
def get_employee(emp_id: int, db: Session = Depends(get_db)): return get_emp(db, emp_id)

@app.post("/employees/{emp_id}/predict", response_model=PredictionOut, dependencies=auth)
def predict_employee(emp_id: int, explainer: str = Query("occlusion", pattern="^(occlusion|shapley)$"), db: Session = Depends(get_db), who: str = Depends(actor)):
    e = get_emp(db, emp_id); res = score_and_store(db, e, explainer)
    audit(db, who, "prediction.create", {"employee_id": emp_id, "risk": res["risk"]}); db.commit(); return res

@app.get("/employees/{emp_id}/risk-curve", dependencies=auth)
def risk_curve(emp_id: int, db: Session = Depends(get_db)):
    if app.state.survival is None: raise HTTPException(503, "Survival model not trained (python -m app.train_survival)")
    curve = app.state.survival.risk_curve(to_df([get_emp(db, emp_id)]))[0]
    return {"employee_id": emp_id, "cumulative_risk_by_month": [round(float(v), 4) for v in curve]}

@app.get("/employees/{emp_id}/predictions", dependencies=auth)
def prediction_history(emp_id: int, db: Session = Depends(get_db)):
    ps = db.scalars(select(Prediction).where(Prediction.employee_id == emp_id).order_by(Prediction.id.desc()).limit(50)).all()
    return [{"id": p.id, "risk": p.risk, "band": p.band, "model_version": p.model_version, "created_at": p.created_at,
             "drivers": p.drivers, "recommendations": p.recommendations} for p in ps]

@app.get("/high-risk", dependencies=auth)
def high_risk(top: int = Query(20, le=200), department: str | None = None, db: Session = Depends(get_db)):
    rows = [(p, e) for p, e in latest_rows(db) if not department or e.department == department]
    rows.sort(key=lambda pe: -pe[0].risk)
    return [{"employee_id": e.id, "external_id": e.external_id, "department": e.department, "risk": p.risk,
             "band": p.band, "top_driver": (p.drivers or [{}])[0].get("feature"),
             "top_action": (p.recommendations or [{}])[0].get("action")} for p, e in rows[:top]]

@app.get("/analytics/summary", dependencies=auth)
def summary(db: Session = Depends(get_db)):
    rows = latest_rows(db)
    if not rows: return {"employees_scored": 0}
    df = pd.DataFrame([{"risk": p.risk, "band": p.band, "department": e.department} for p, e in rows])
    return {"employees_scored": len(df), "avg_risk": round(df.risk.mean(), 4),
            "by_band": df.band.value_counts().to_dict(),
            "by_department": df.groupby("department").risk.mean().round(4).to_dict()}

@app.get("/analytics/fairness", dependencies=auth)
def fairness(db: Session = Depends(get_db)):
    rows = latest_rows(db)
    if not rows: return {"groups": []}
    df = pd.DataFrame([{"gender": e.gender, "department": e.department, "flagged": p.flagged, "risk": p.risk,
                        "age_band": "<30" if e.age < 30 else "30-45" if e.age < 45 else "45+"} for p, e in rows])
    out = [{"attribute": a, "group": str(k), "n": len(s), "flag_rate": round(s.flagged.mean(), 4), "avg_risk": round(s.risk.mean(), 4)}
           for a in ["gender", "age_band", "department"] for k, s in df.groupby(a)]
    return {"groups": out, "note": "Flag-rate gaps can reflect real base-rate differences; review with HR/legal before acting."}

@app.post("/interventions", response_model=InterventionOut, status_code=201, dependencies=auth)
def create_intervention(data: InterventionIn, db: Session = Depends(get_db), who: str = Depends(actor)):
    get_emp(db, data.employee_id); i = Intervention(**data.model_dump()); db.add(i)
    audit(db, who, "intervention.create", data.model_dump()); db.commit(); return i

@app.patch("/interventions/{iid}", response_model=InterventionOut, dependencies=auth)
def update_intervention(iid: int, patch: InterventionPatch, db: Session = Depends(get_db), who: str = Depends(actor)):
    i = db.get(Intervention, iid)
    if not i: raise HTTPException(404, "Intervention not found")
    for k, v in patch.model_dump(exclude_unset=True).items(): setattr(i, k, v)
    audit(db, who, "intervention.update", {"id": iid, **patch.model_dump(exclude_unset=True)}); db.commit(); return i

@app.get("/employees/{emp_id}/interventions", response_model=list[InterventionOut], dependencies=auth)
def list_interventions(emp_id: int, db: Session = Depends(get_db)):
    return db.scalars(select(Intervention).where(Intervention.employee_id == emp_id).order_by(Intervention.id.desc())).all()

@app.delete("/employees/{emp_id}", status_code=204, dependencies=auth)
def delete_employee(emp_id: int, db: Session = Depends(get_db), who: str = Depends(actor)):
    e = get_emp(db, emp_id)
    for M in (Prediction, Intervention):  # explicit cascade (works on SQLite too); supports data-erasure requests
        for r in db.scalars(select(M).where(M.employee_id == emp_id)): db.delete(r)
    db.delete(e); audit(db, who, "employee.delete", {"employee_id": emp_id}); db.commit()
