/** @type {import('next').NextConfig} */
// output: "export" genera un sitio estático en out/ que sirve el backend (FastAPI).
// La página corre toda en el navegador ("use client"), así que no necesita servidor de Node.
const nextConfig = {
  output: "export",
  images: { unoptimized: true },
};

export default nextConfig;
