import Link from "next/link";

export default function Home() {
  return (
    <>
      <h1>ClaimGuard</h1>
      <p className="muted">Choose your side.</p>
      <div className="sides">
        <section className="card">
          <h2>I&apos;m a policyholder</h2>
          <ul>
            <li>
              <Link href="/claim/new">File a claim</Link>
            </li>
            <li>
              <Link href="/claim">Track a claim</Link>
            </li>
          </ul>
        </section>
        <section className="card">
          <h2>I&apos;m an adjuster</h2>
          <ul>
            <li>
              <Link href="/adjuster">All claims</Link>
            </li>
            <li>
              <Link href="/adjuster/reviews">Review queue</Link>
            </li>
          </ul>
        </section>
      </div>
    </>
  );
}
