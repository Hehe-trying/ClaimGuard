import type { Metadata } from "next";
import Link from "next/link";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "ClaimGuard",
  description: "File and track auto-insurance claims, and review the claims the ClaimGuard agent triaged.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="topbar">
          <Link href="/" className="brand">
            ClaimGuard
          </Link>
          <nav>
            <Link href="/claim/new">File a claim</Link>
            <Link href="/claim">Track a claim</Link>
            <Link href="/adjuster">All claims</Link>
            <Link href="/adjuster/reviews">Review queue</Link>
          </nav>
        </header>
        <main>{children}</main>
      </body>
    </html>
  );
}
