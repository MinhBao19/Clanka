import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({

    plugins: [
        react(),
    ],

    server: {

        host: "0.0.0.0",

        port: 8080,

        strictPort: true,

        proxy: {
            "/api/profiles": { target: "http://web:8080", changeOrigin: false },
            "/api/deployment": { target: "http://web:8080", changeOrigin: false },
            "/api/network": { target: "http://web:8080", changeOrigin: false },
            "/api/status": { target: "http://web:8080", changeOrigin: false },
            "/api/lab": { target: "http://web:8080", changeOrigin: false },
            "/api/arm": { target: "http://web:8080", changeOrigin: false },
            "/api/disarm": { target: "http://web:8080", changeOrigin: false },
            "/api/target": { target: "http://web:8080", changeOrigin: false },


            "/api": {

                target: "http://simulator:8000",

                changeOrigin: true,
            },

            "/ws": {

                target: "ws://simulator:8000",

                ws: true,

                changeOrigin: true,
            },
        },
    },
});
