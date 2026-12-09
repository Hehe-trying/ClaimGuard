"use client";

import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";
import type { ClaimStatusView, FormOptions, NewClaim, Severity } from "@/lib/types";
import { formatMoney } from "../../ui";

const NO_COLLISION = ["Vehicle Theft", "Parked Car"];

function triState(value: string): boolean | null {
  if (value === "yes") return true;
  if (value === "no") return false;
  return null;
}

function today(): string {
  return new Date().toLocaleDateString("en-CA");
}

function Choice({
  label,
  value,
  onChange,
  options,
  disabled = false,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  options: { value: string; text: string }[];
  disabled?: boolean;
}) {
  return (
    <label>
      {label}
      <select
        value={value}
        onChange={(event) => onChange(event.target.value)}
        required={!disabled}
        disabled={disabled}
      >
        <option value="" disabled>
          Choose…
        </option>
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.text}
          </option>
        ))}
      </select>
    </label>
  );
}

function plain(values: (string | number)[]): { value: string; text: string }[] {
  return values.map((value) => ({ value: String(value), text: String(value) }));
}

function span(range: [number, number]): number[] {
  const values: number[] = [];
  for (let n = range[0]; n <= range[1]; n++) values.push(n);
  return values;
}

const YES_NO_UNKNOWN = [
  { value: "yes", text: "Yes" },
  { value: "no", text: "No" },
  { value: "unknown", text: "Unknown" },
];

export function ClaimForm({ options }: { options: FormOptions }) {
  const router = useRouter();
  const [policyState, setPolicyState] = useState("");
  const [policyCsl, setPolicyCsl] = useState("");
  const [deductable, setDeductable] = useState("");
  const [bindDate, setBindDate] = useState("");
  const [premium, setPremium] = useState("");
  const [make, setMake] = useState("");
  const [model, setModel] = useState("");
  const [year, setYear] = useState("");
  const [incidentDate, setIncidentDate] = useState("");
  const [hour, setHour] = useState("");
  const [incidentType, setIncidentType] = useState("");
  const [severity, setSeverity] = useState("");
  const [collision, setCollision] = useState("");
  const [vehicles, setVehicles] = useState("");
  const [witnesses, setWitnesses] = useState("");
  const [injuries, setInjuries] = useState("");
  const [authorities, setAuthorities] = useState("");
  const [police, setPolice] = useState("");
  const [propertyDamage, setPropertyDamage] = useState("");
  const [injuryClaim, setInjuryClaim] = useState("");
  const [propertyClaim, setPropertyClaim] = useState("");
  const [vehicleClaim, setVehicleClaim] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const collisionOff = NO_COLLISION.includes(incidentType);
  const total =
    (Number(injuryClaim) || 0) + (Number(propertyClaim) || 0) + (Number(vehicleClaim) || 0);

  function chooseMake(value: string) {
    setMake(value);
    setModel("");
  }

  function chooseIncidentType(value: string) {
    setIncidentType(value);
    if (NO_COLLISION.includes(value)) setCollision("");
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const claim: NewClaim = {
      policy_state: policyState,
      policy_csl: policyCsl,
      policy_deductable: Number(deductable),
      policy_bind_date: bindDate,
      policy_annual_premium: Number(premium),
      auto_make: make,
      auto_model: model,
      auto_year: Number(year),
      incident_date: incidentDate,
      incident_hour_of_the_day: Number(hour),
      incident_type: incidentType,
      incident_severity: severity as Severity,
      collision_type: collisionOff ? null : collision,
      number_of_vehicles_involved: Number(vehicles),
      witnesses: Number(witnesses),
      bodily_injuries: Number(injuries),
      authorities_contacted: authorities,
      police_report_available: triState(police),
      property_damage: triState(propertyDamage),
      injury_claim: Number(injuryClaim),
      property_claim: Number(propertyClaim),
      vehicle_claim: Number(vehicleClaim),
    };
    setSending(true);
    setError(null);
    try {
      const response = await fetch("/api/claims", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(claim),
      });
      const body = await response.json();
      if (response.status === 201) {
        router.push(`/claim/${encodeURIComponent((body as ClaimStatusView).claim_id)}`);
        return;
      }
      setError(body.detail);
    } catch {
      setError("Couldn't reach the dashboard server.");
    } finally {
      setSending(false);
    }
  }

  return (
    <form onSubmit={submit}>
      <fieldset>
        <legend>Your policy</legend>
        <div className="form-grid">
          <Choice
            label="Policy state"
            value={policyState}
            onChange={setPolicyState}
            options={plain(options.policy_state)}
          />
          <Choice
            label="Coverage limit (CSL)"
            value={policyCsl}
            onChange={setPolicyCsl}
            options={plain(options.policy_csl)}
          />
          <Choice
            label="Deductible"
            value={deductable}
            onChange={setDeductable}
            options={plain(options.policy_deductable)}
          />
          <label>
            Policy start date
            <input
              type="date"
              value={bindDate}
              max={today()}
              onChange={(event) => setBindDate(event.target.value)}
              required
            />
          </label>
          <label>
            Annual premium
            <input
              type="number"
              value={premium}
              min={0.01}
              step={0.01}
              onChange={(event) => setPremium(event.target.value)}
              required
            />
          </label>
        </div>
      </fieldset>

      <fieldset>
        <legend>Your vehicle</legend>
        <div className="form-grid">
          <Choice
            label="Make"
            value={make}
            onChange={chooseMake}
            options={plain(Object.keys(options.auto_models))}
          />
          <Choice
            label="Model"
            value={model}
            onChange={setModel}
            options={plain(options.auto_models[make] ?? [])}
            disabled={make === ""}
          />
          <label>
            Year
            <input
              type="number"
              value={year}
              min={options.auto_year_min}
              max={options.auto_year_max}
              step={1}
              onChange={(event) => setYear(event.target.value)}
              required
            />
          </label>
        </div>
      </fieldset>

      <fieldset>
        <legend>The incident</legend>
        <div className="form-grid">
          <label>
            Incident date
            <input
              type="date"
              value={incidentDate}
              min={bindDate}
              max={today()}
              onChange={(event) => setIncidentDate(event.target.value)}
              required
            />
          </label>
          <Choice
            label="Hour of the day"
            value={hour}
            onChange={setHour}
            options={plain(span([0, 23]))}
          />
          <Choice
            label="Incident type"
            value={incidentType}
            onChange={chooseIncidentType}
            options={plain(options.incident_type)}
          />
          <Choice
            label="Severity"
            value={severity}
            onChange={setSeverity}
            options={plain(options.incident_severity)}
          />
          <Choice
            label="Collision type"
            value={collision}
            onChange={setCollision}
            options={plain(options.collision_type)}
            disabled={collisionOff}
          />
          <Choice
            label="Vehicles involved"
            value={vehicles}
            onChange={setVehicles}
            options={plain(span(options.ranges.number_of_vehicles_involved))}
          />
          <Choice
            label="Witnesses"
            value={witnesses}
            onChange={setWitnesses}
            options={plain(span(options.ranges.witnesses))}
          />
          <Choice
            label="Bodily injuries"
            value={injuries}
            onChange={setInjuries}
            options={plain(span(options.ranges.bodily_injuries))}
          />
          <Choice
            label="Authorities contacted"
            value={authorities}
            onChange={setAuthorities}
            options={plain(options.authorities_contacted)}
          />
          <Choice
            label="Police report available"
            value={police}
            onChange={setPolice}
            options={YES_NO_UNKNOWN}
          />
          <Choice
            label="Property damage"
            value={propertyDamage}
            onChange={setPropertyDamage}
            options={YES_NO_UNKNOWN}
          />
        </div>
      </fieldset>

      <fieldset>
        <legend>Amounts claimed (USD)</legend>
        <div className="form-grid">
          <label>
            Injury claim
            <input
              type="number"
              value={injuryClaim}
              min={0}
              step={1}
              onChange={(event) => setInjuryClaim(event.target.value)}
              required
            />
          </label>
          <label>
            Property claim
            <input
              type="number"
              value={propertyClaim}
              min={0}
              step={1}
              onChange={(event) => setPropertyClaim(event.target.value)}
              required
            />
          </label>
          <label>
            Vehicle claim
            <input
              type="number"
              value={vehicleClaim}
              min={1}
              step={1}
              onChange={(event) => setVehicleClaim(event.target.value)}
              required
            />
          </label>
        </div>
        <p>
          Total: <strong>{formatMoney(total)}</strong>
        </p>
      </fieldset>

      {error && <p className="error">{error}</p>}
      <button type="submit" disabled={sending}>
        {sending ? "Submitting…" : "Submit claim"}
      </button>
    </form>
  );
}
