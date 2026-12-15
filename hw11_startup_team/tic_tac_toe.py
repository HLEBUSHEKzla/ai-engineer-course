class Board:
    def __init__(self):
        # Ігрове поле 3×3, заповнене порожніми клітинками
        self.grid = [[' ' for _ in range(3)] for _ in range(3)]

    def display(self):
        # Виводить поточний стан поля в консоль
        for i, row in enumerate(self.grid):
            print(' | '.join(row))
            if i < 2:
                print('-' * 9)

    def is_cell_free(self, row, col):
        # Перевіряє, чи клітинка вільна
        return self.grid[row][col] == ' '

    def place_mark(self, row, col, symbol):
        # Ставить знак гравця на вказану клітинку
        self.grid[row][col] = symbol

    def check_winner(self, symbol):
        # Перевіряє перемогу: рядки, стовпці, дві діагоналі
        # Рядки
        for row in self.grid:
            if all(cell == symbol for cell in row):
                return True
        # Стовпці
        for col in range(3):
            if all(self.grid[row][col] == symbol for row in range(3)):
                return True
        # Діагоналі
        if all(self.grid[i][i] == symbol for i in range(3)):
            return True
        if all(self.grid[i][2 - i] == symbol for i in range(3)):
            return True
        return False

    def is_full(self):
        # Перевіряє, чи всі клітинки зайняті (нічия)
        return all(cell != ' ' for row in self.grid for cell in row)


class InputHandler:
    @staticmethod
    def get_move(board):
        # Зчитує координати з консолі та валідує їх
        while True:
            try:
                coords = input("Введіть координати (рядок стовпець, наприклад 1 2): ").split()
                if len(coords) != 2:
                    print("Будь ласка, введіть два числа: рядок та стовпець.")
                    continue
                row, col = int(coords[0]) - 1, int(coords[1]) - 1
                if not (0 <= row < 3 and 0 <= col < 3):
                    print("Координати повинні бути в межах від 1 до 3.")
                    continue
                if not board.is_cell_free(row, col):
                    print("Ця клітинка вже зайнята. Оберіть іншу.")
                    continue
                return row, col
            except ValueError:
                print("Некоректний ввід. Введіть числа.")


class Player:
    def __init__(self, name, symbol):
        self.name = name
        self.symbol = symbol

    def make_move(self, board):
        # Запитує у користувача координати ходу через InputHandler
        return InputHandler.get_move(board)


class Game:
    def __init__(self):
        self.board = Board()
        self.player1 = Player("Гравець 1", 'X')
        self.player2 = Player("Гравець 2", 'O')
        self.current_player = self.player1

    def switch_player(self):
        # Змінює поточного гравця
        self.current_player = self.player2 if self.current_player == self.player1 else self.player1

    def play_round(self):
        # Один ігровий раунд
        self.board = Board()
        self.current_player = self.player1
        game_active = True

        while game_active:
            self.board.display()
            print(f"Хід гравця {self.current_player.name} ({self.current_player.symbol})")
            row, col = self.current_player.make_move(self.board)
            self.board.place_mark(row, col, self.current_player.symbol)

            if self.board.check_winner(self.current_player.symbol):
                self.board.display()
                print(f"Гравець {self.current_player.name} переміг!")
                game_active = False
            elif self.board.is_full():
                self.board.display()
                print("Нічия!")
                game_active = False
            else:
                self.switch_player()

    def start(self):
        # Запуск гри з можливістю реваншу
        while True:
            self.play_round()
            again = input("Бажаєте грати ще раз? (т/н): ").strip().lower()
            if again != 'т':
                print("Дякуємо за гру!")
                break


if __name__ == "__main__":
    game = Game()
    game.start()
