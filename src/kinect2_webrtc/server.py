from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
from typing import Optional

from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaBlackhole

from .media import OpenCVSource, LibFreenect2Source, SourceVideoTrack


ROOT = Path(__file__).resolve().parent


def create_source(args) -> SourceVideoTrack:
    if args.source == "opencv":
        source = OpenCVSource(
            device=args.device,
            width=args.width,
            height=args.height,
            fps=args.fps,
            stream=args.stream,
            depth_model=args.opencv_depth_model,
            depth_device=args.opencv_depth_device,
            depth_downscale=args.opencv_depth_downscale,
            depth_upscale_output=args.opencv_depth_upscale_output,
        )
    elif args.source == "kinect":
        source = LibFreenect2Source(
            stream=args.stream,
            width=args.width,
            height=args.height,
            fps=args.fps,
            lib_path=args.kinect_lib,
            min_depth_m=args.min_depth,
            max_depth_m=args.max_depth,
        )
    else:
        raise ValueError(f"Unknown source: {args.source}")
    return SourceVideoTrack(source=source, fps=args.fps or 30)


def index_html() -> str:
    return (ROOT / "static" / "index.html").read_text()


async def run_server(args) -> None:
    pcs: set[RTCPeerConnection] = set()
    recorder = MediaBlackhole()

    track = create_source(args)
    # Log the effective depth range when streaming depth to avoid unit confusion
    try:
        if isinstance(track.source, LibFreenect2Source) and args.stream == "depth":
            print(f"Depth range: {track.source.min_depth_m:.3f}m .. {track.source.max_depth_m:.3f}m (near=white, far=black)")
    except Exception:
        pass
    await track.source.start()

    def _cors_headers(request: web.Request) -> dict[str, str]:
        origin = request.headers.get("Origin") or "*"
        req_headers = request.headers.get("Access-Control-Request-Headers", "Content-Type")
        return {
            "Access-Control-Allow-Origin": origin,
            "Vary": "Origin",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": req_headers,
            "Access-Control-Max-Age": "86400",
        }

    @web.middleware
    async def cors_middleware(request: web.Request, handler):
        if request.method == "OPTIONS":
            # Preflight response
            return web.Response(headers=_cors_headers(request))
        resp = await handler(request)
        # Attach CORS headers to all responses
        try:
            resp.headers.update(_cors_headers(request))
        except Exception:
            pass
        return resp

    async def on_shutdown(app: web.Application) -> None:
        coros = [pc.close() for pc in pcs]
        if coros:
            await asyncio.gather(*coros)
        await track.source.stop()

    async def index(request: web.Request) -> web.Response:
        return web.Response(content_type="text/html", text=index_html())

    async def offer(request: web.Request) -> web.Response:
        params = await request.json()
        offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
        pc = RTCPeerConnection()
        pcs.add(pc)

        @pc.on("connectionstatechange")
        async def on_connectionstatechange() -> None:
            if pc.connectionState in ("failed", "closed", "disconnected"):
                await pc.close()
                pcs.discard(pc)

        pc.addTrack(track)
        await pc.setRemoteDescription(offer)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return web.Response(
            content_type="application/json",
            text=json.dumps({
                "sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type,
            }),
        )

    app = web.Application(middlewares=[cors_middleware])
    app.on_shutdown.append(on_shutdown)
    app.router.add_get("/", index)
    app.router.add_post("/offer", offer)
    app.router.add_static("/static", str(ROOT / "static"))

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port)
    await site.start()
    print(f"Server running at http://{args.host}:{args.port}")
    print("Open the page and click Start to view stream.")

    # Run forever
    while True:
        await asyncio.sleep(3600)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Kinect v2 WebRTC video streamer")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--source", choices=["opencv", "kinect"], default="kinect")
    p.add_argument("--stream", choices=["color", "depth", "ir"], default="depth")
    p.add_argument("--device", type=int, default=0, help="OpenCV camera index for 'opencv' source")
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--opencv-depth-model", choices=["midas_small"], default="midas_small", help="Depth estimator when using --source opencv --stream depth")
    p.add_argument("--opencv-depth-device", default="auto", help="PyTorch device for OpenCV depth model (cpu, cuda, auto)")
    p.add_argument("--opencv-depth-downscale", type=float, default=1.0, help="Downscale factor (0<value<=1) before depth inference")
    p.add_argument(
        "--opencv-depth-upscale-output",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Upscale depth frames back to camera resolution after inference",
    )
    p.add_argument("--kinect-lib", type=str, default=None, help="Path to kinect2shim dynamic library")
    # Defaults align with LibFreenect2Source (meters)
    p.add_argument("--min-depth", type=float, default=0.25, help="Min depth in meters for grayscale mapping")
    p.add_argument("--max-depth", type=float, default=2.0, help="Max depth in meters for grayscale mapping")
    return p


def main(argv: Optional[list[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO)
    args = build_arg_parser().parse_args(argv)
    try:
        asyncio.run(run_server(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
