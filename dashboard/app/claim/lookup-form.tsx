export function LookupForm() {
  return (
    <form method="get" action="/claim" className="buttons">
      <input name="id" aria-label="Claim id" placeholder="N0001" required />
      <button type="submit">Track</button>
    </form>
  );
}
