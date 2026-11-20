from common import run_d_l


if __name__ == "__main__":
    for d_l in (96, 192, 256, 384, 768):
        run_d_l(d_l)
