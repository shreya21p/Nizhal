import argparse,json
def main():
    p=argparse.ArgumentParser(); p.add_argument('video'); p.add_argument('out'); p.add_argument('--image-points',required=True); p.add_argument('--world-points',required=True); a=p.parse_args(); json.dump({'image_pts':json.loads(a.image_points),'world_pts':json.loads(a.world_points)},open(a.out,'w'),indent=2)
if __name__=='__main__': main()
