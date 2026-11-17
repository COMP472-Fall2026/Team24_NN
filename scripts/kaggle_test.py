from kaggle.api.kaggle_api_extended import KaggleApi


def test_check_kaggle_auth():
    api = KaggleApi()
    api.authenticate()  # reads KAGGLE_API_TOKEN from env
    api.competitions_list(page=1)  # throws if the token is invalid


if __name__ == "__main__":
    test_check_kaggle_auth()
