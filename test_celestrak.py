import requests

def check_celestrak(norad_id):
    url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={norad_id}&FORMAT=TLE"
    print(f"Fetching: {url}")
    try:
        response = requests.get(url, timeout=10)
        print(f"Status Code: {response.status_code}")
        print(f"Content:\n{response.text}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    # Test with a known decayed object (TIANGONG-1)
    check_celestrak(37820)
    # Test with a known active object (ISS)
    check_celestrak(25544)
