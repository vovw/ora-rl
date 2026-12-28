#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
cp scripts/real2sim/sim.html outputs/home-fit/episode1/sim/index.html
cd outputs/home-fit/episode1
ffmpeg -loglevel error -y -ss 8 -i sim/pick.mp4 -frames:v 1 -q:v 2 sim/poster.jpg
zip -q -r yam-bottle-sim.zip sim -x '*__pycache__*'
