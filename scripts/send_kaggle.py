from kaggle.api.kaggle_api_extended import KaggleApi


def submit_to_kaggle(competition, file_path, message):
    api = KaggleApi()
    api.authenticate()  # reads KAGGLE_API_TOKEN from env
    api.competition_submit(file_name=file_path, message=message, competition=competition)


if __name__ == "__main__":
    competition = "titanic"
    file_path = "submission.csv"
    message = "submission"

    submit_to_kaggle(competition, file_path, message)
