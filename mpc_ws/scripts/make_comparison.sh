#!/usr/bin/env bash
# Side-by-side: the human demonstration as reconstructed in 3D, next to the
# UR5e reproducing it in MuJoCo. Both panels run on the SAME demo clock -- the
# robot frames were rendered at the reference video's timestamps -- so matching
# moments sit at matching positions in the bar.
set -euo pipefail

# human panel, robot panel, output -- all arguments, because pairing one
# take's robot with another take's human is an easy and invisible mistake
REF=${3:-/home/anish/cross-embodiment-gap/Videos/pipeline_3d_cardbox_clean.mp4}
SIM=${2:-/home/anish/cross-embodiment-gap/runs/cardbox/sim/robot_retarget.mp4}
OUT=${1:-/home/anish/cross-embodiment-gap/runs/cardbox/sim/human_vs_robot.mp4}
F=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf

ffmpeg -loglevel error -y -i "$REF" -i "$SIM" -filter_complex "
  [0:v]crop=620:540:230:30,scale=-2:540,pad=960:560:(ow-iw)/2:(oh-ih)/2:black,
       drawtext=fontfile=$F:text='HUMAN  —  monocular video → 3D reconstruction':
                x=24:y=h-40:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8[L];
  [1:v]scale=960:-2,pad=960:560:(ow-iw)/2:(oh-ih)/2:black,
       drawtext=fontfile=$F:text='UR5e  —  object-pose retarget, MuJoCo physics':
                x=24:y=h-40:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8[R];
  [L][R]hstack=inputs=2,
       drawtext=fontfile=$F:text='cardbox pick-and-place  ·  same demo clock':
                x=(w-tw)/2:y=16:fontsize=24:fontcolor=0x66E0FF:box=1:boxcolor=black@0.6:boxborderw=10,
       drawbox=x=960:y=0:w=2:h=ih:color=0x66E0FF@0.8:t=fill
  " -c:v libx264 -pix_fmt yuv420p -crf 18 -r 12 "$OUT"

echo "wrote $OUT"
ffprobe -v error -show_entries stream=width,height,nb_frames -show_entries format=duration -of default=nw=1 "$OUT"
