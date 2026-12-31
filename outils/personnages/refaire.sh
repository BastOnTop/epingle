cd /tmp/mh/w; python3 tout.py 2>&1 | grep -iE "error|line " ; [ -n "$V" ] && python3 pieces.py 2>&1 | grep -iE "error|line "; python3 sortir.py && node alleger.mjs | tail -1
